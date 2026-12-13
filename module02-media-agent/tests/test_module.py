"""CPU only. Model calls, GPU rendering and cloud transports in these tests are simulated."""

import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Box
import unittest as t
from unittest.mock import Mock, patch

os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
os.environ["PYDANTIC_AI_NO_VERSION_CHECK"] = "1"
import nebius_serverless as ns
from pydantic_ai import models, ModelRetry
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel, DeltaToolCall
from pydantic import ValidationError
from PIL import Image
from common import Run, SetupError, read_json, write_json
from cloud import Cloud, config, name, estimate, verify
from course import lesson04 as card
from leo import leo
from piping import draw
from main import check, parse
from vision import RECORDED, RECORDS, Review, CHECKS, compare
from worker import batch, validate

models.ALLOW_MODEL_REQUESTS = False


def scripted(*responses):
    replies = iter(responses)

    def respond(messages, info):
        m = next(replies)
        p = TextPart(m) if isinstance(m, str) else ToolCallPart(*m)
        return ModelResponse(parts=[p])

    async def stream(messages, info):
        m = next(replies)
        yield m if isinstance(m, str) else {0: DeltaToolCall(name=m[0], json_args=json.dumps(m[1]))}

    return FunctionModel(respond, stream_function=stream)


def vote(ok):
    return dict(
        **{k: ok for k in CHECKS},
        reason="simulated",
        verdict="PASS" if ok else "RETRY",
        fix="" if ok else "Remove crossing pipe.",
    )


class Rules(t.TestCase):
    def test_files(self):
        self.assertEqual(check()["piping_files"], 10)

    def test_invalid_verdicts(self):
        for change in [
            dict(reason=" "),
            dict(no_extras=False),
            dict(connected="true"),
            dict(fix="redo"),
            dict(other="x"),
            dict(verdict="YES"),
        ]:
            with self.assertRaises(ValidationError):
                Review(**(vote(True) | change))
        with self.assertRaises(ValidationError):
            Review(**(vote(False) | {"fix": " "}))

    def test_card_budget_and_gate(self):
        c = card.Card(max_batches=1)
        ctx = Box(deps=c)
        names = card.generate_keyframe_options(ctx, ["a"])
        self.assertEqual(names, card.generate_keyframe_options(ctx, ["a"]))
        self.assertTrue(card.generate_keyframe_options(ctx, ["b"]).startswith("Stop"))
        for k in [*names, "foreign"]:
            with self.assertRaises(ModelRetry):
                card.generate_video(ctx, "motion", k)
        for k in names:
            c.reviews[k] = card.Review(verdict="RETRY", problems=["fixture test"], fix="redo")
            self.assertTrue(card.gate(c, k))
        self.assertEqual(len(c.reviews), 2)
        self.assertIsNone(c.clips)
        c.reviews[names[0]] = card.Review(verdict="PASS", problems=[], fix="")
        self.assertEqual(card.generate_video(ctx, "motion", names[0]), card.CLIP)
        self.assertTrue(card.gate(c, names[0]))

    def test_metrics(self):
        self.assertAlmostEqual(estimate(210, 2.07, 4)["per_image_usd"], 0.0301875)
        self.assertIsNone(estimate(20, 2, 0)["per_image_usd"])
        self.assertEqual(compare([dict(reference="PASS", verdict="ERROR")])["false_rejects"], 0)
        with self.assertRaises(ValueError):
            estimate(float("nan"), 2, 1)

    def test_authorization(self):
        with patch.dict(os.environ, H200_USD_PER_HOUR="3"):
            for b in [None, 0.2, float("inf"), float("nan")]:
                with self.assertRaises(SetupError):
                    config(1, b)
        for args in [["draw"], ["five", "--allow-api"], ["q6", "--local", "--gpu-budget", "9"]]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(args)

    def test_dynamic_worker_and_integrity(self):
        req = dict(name=name(), size=[832, 480], items=[dict(prompt="test", seed=7)])
        for bad in [
            dict(items=[]),
            dict(items=req["items"] * 5),
            dict(name="../escape"),
            dict(items=[dict(prompt="x", seed=True)]),
            dict(size=[1024, 800]),
        ]:
            with self.assertRaises(ValueError):
                validate(req | bad)
        torch = Mock()
        torch.cuda.get_device_name.return_value = "mock H200"
        pipe = Mock(return_value=Box(images=[Image.new("RGB", (832, 480))]))
        with TemporaryDirectory() as temp:
            batch(req, Path(temp), (pipe, torch, 1.0))
            folder = Path(temp) / "module02" / req["name"]
            self.assertEqual(len(verify(folder, req)), 1)
            self.assertEqual(pipe.call_args.kwargs["prompt"], "test")
            torch.Generator.return_value.manual_seed.assert_called_once_with(7)
            path = folder / "metrics.json"
            m = read_json(path)
            m["images"][0]["sha256"] = "invalid"
            write_json(path, m)
            with self.assertRaises(ValueError):
                verify(folder, req)

    def test_cloud_specs_and_failed_job_cleanup(self):
        with (
            TemporaryDirectory() as d,
            patch("cloud.config", return_value=(1, dict(image="test/image:1", gpu="h200", pricing="spot"))),
        ):
            cloud = Cloud(Run("test", Path(d) / "out"), 1, 1)
            spec = cloud.spec(name())
            ns.JobSpec(**spec, command=["python", "/m02/worker.py"], timeout=1200)
            ns.EndpointSpec(
                **spec, port=8000, auth="token", command=["python", "/m02/worker.py", "--serve"]
            )
            job = Mock(id="test", status="ERROR", record={})
            with (
                patch.dict(os.environ, BUCKET="test-bucket", S3_ENDPOINT_URL="https://example.org"),
                patch("cloud.ns.Job", return_value=job),
                patch("cloud.subprocess.run"),
                patch("cloud.cleanup") as clean,
                self.assertRaises(SetupError),
            ):
                cloud.job([dict(prompt="p", seed=42)], (1024, 1024))
            clean.assert_called_once_with(cloud.run, "job", job)
            job.create.assert_called_once()


class Agents(t.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.r = Run("test", Path(temp.name) / "out")

    async def test_endpoint_selection(self):
        m = scripted(
            ("start_endpoint", {"model": "qwen"}),
            ("generate_image", {"prompt": "bike"}),
            ("stop_endpoint", {"model": "qwen"}),
            "done",
        )
        s = await leo(self.r, 1, m)
        self.assertEqual(s["call_count"], 3)
        self.assertEqual(s["generated"], 0)

    async def test_finally_after_endpoint_error(self):
        cloud = Mock()
        cloud.start.side_effect = RuntimeError("mock")
        with self.assertRaises(RuntimeError):
            await leo(self.r, 1, scripted(("start_endpoint", {"model": "qwen"})), cloud)
        cloud.close.assert_called_once()

    async def test_six_prompts_refused_then_four(self):
        def call(n):
            return ("generate_keyframe_options", dict(prompts=[str(i) for i in range(n)]))

        m = scripted(call(6), call(4), ("final_result", {"response": ["example"]}))
        s = await leo(self.r, 2, m)
        self.assertEqual(s["batch_sizes"], [6, 4])
        self.assertEqual(s["valid_options"], 4)
        self.assertIsNone(s["q3_per_image_usd"])

    async def test_retry_then_pass(self):
        gen = lambda d: ("generate_qwen", dict(reinforcements=[d]))
        check = ("review_images", {})
        m = scripted(check, gen("first"), check, check, "done", gen("second"), check, "done")
        j = scripted(("final_result", vote(False)), ("final_result", vote(True)))
        cloud = Mock(costs=[dict(gpu_estimate_usd=1)] * 2)
        paths = [self.r.folder / f"{k}.png" for k in ["P001", "P004"]]
        for p in paths:
            p.write_bytes((RECORDED / p.name).read_bytes())
        cloud.job.side_effect = [[p] for p in paths]
        s = await draw(self.r, {"P001": RECORDS["P001"]}, m, j, cloud, 2)
        self.assertEqual(s["rescued"], 1)
        self.assertEqual(s["gpu_usd_per_accepted"], 2)
        self.assertEqual(cloud.job.call_count, 2)
        self.assertIn("Remove crossing", cloud.job.call_args.args[0][0]["prompt"])
        self.assertEqual((self.r.folder / s["accepted"]["P001"]).read_bytes(), paths[1].read_bytes())

    async def test_limits_and_no_reroll(self):
        actions = []
        for i in range(3):
            actions.extend(
                [("generate_qwen", dict(reinforcements=[str(i)])), ("review_images", {}), "PASS"]
            )
        m = scripted(*actions)
        j = scripted(("final_result", vote(False)))
        c = Mock(costs=[dict(gpu_estimate_usd=1)] * 3)
        path = self.r.folder / "a.png"
        path.write_bytes((RECORDED / "P001.png").read_bytes())
        c.job.return_value = [path]
        s = await draw(self.r, {"P001": RECORDS["P001"]}, m, j, c, 2)
        self.assertFalse(s["accepted"])
        self.assertIsNone(s["gpu_usd_per_accepted"])
        self.assertEqual(s["reviews"], 1)
        self.assertEqual(c.job.call_count, 3)
        with self.assertRaises(ValueError):
            await draw(self.r, {"P001": RECORDS["P001"]}, m, j, c, 3)

    async def test_no_self_approval(self):
        from pydantic_ai.exceptions import UnexpectedModelBehavior

        with self.assertRaises(UnexpectedModelBehavior):
            await draw(self.r, {"P001": RECORDS["P001"]}, scripted(*["PASS"] * 4), scripted())
        self.assertFalse(list(self.r.folder.glob("accepted*")))


class Official(t.TestCase):
    def test_model_mapping_and_judge_prompt(self):
        import official_runs as o
        from course.agent_utils import FALLBACK_NAMES, MODEL_NAME

        with patch.dict(os.environ, {"NEBIUS_API_KEY": ""}):
            for n in (MODEL_NAME, *FALLBACK_NAMES):
                self.assertIn(n, o.OPENROUTER)
            self.assertEqual(o.token_factory_model(MODEL_NAME).model_name, "z-ai/glm-5.3-flash")
        short = card.build_judge(scripted(), short=True)
        full = card.build_judge(scripted())
        text = lambda a: " ".join(getattr(i, "instruction", str(i)) for i in a._instructions)
        self.assertIn("Must not show: people or faces\n", text(short))
        self.assertIn("logos or brand names", text(full))
