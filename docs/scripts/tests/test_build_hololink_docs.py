#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / "build_hololink_docs.py"
SPEC = importlib.util.spec_from_file_location("build_hololink_docs", SCRIPT)
assert SPEC is not None
assert SPEC.loader is not None
BUILD_DOCS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD_DOCS)


class BuildHololinkDocsTestCase(TestCase):
    def test_preview_fallback_matches_fern_5741_branch_normalization(self) -> None:
        with TemporaryDirectory() as temporary:
            fern = Path(temporary)
            (fern / "fern.config.json").write_text('{"organization": "nvidia"}')
            for preview_id, expected_slug in (
                ("jcfr/hsb-3.0-docs-archives", "jcfr-hsb-3-0-docs-archives"),
                ("---Mixed...Name___---", "mixed-name"),
                ("", "default"),
            ):
                with self.subTest(preview_id=preview_id):
                    self.assertEqual(
                        BUILD_DOCS._fallback_preview_url(
                            fern_dir=fern, preview_id=preview_id
                        ),
                        "https://nvidia-preview-"
                        + expected_slug
                        + ".docs.buildwithfern.com/holoscan/sensor-bridge",
                    )

    def test_library_inputs_use_the_current_checkout(self) -> None:
        docs_yml = (
            Path(__file__).resolve().parents[2] / "user_guide" / "fern" / "docs.yml"
        )
        content = docs_yml.read_text(encoding="utf-8")

        assert "path: ../../../src/hololink/emulation" in content
        assert "git:" not in content
        assert (docs_yml.parent / "../../../src/hololink/emulation").resolve().is_dir()

    def test_local_library_generation_requires_docker(self) -> None:
        with patch.object(BUILD_DOCS.shutil, "which", return_value=None):
            assert "requires Docker" in BUILD_DOCS._local_library_runtime_error()

    def test_local_library_generation_requires_running_daemon(self) -> None:
        completed_process = subprocess.CompletedProcess(
            ["docker", "info"],
            1,
            stdout="",
            stderr="Cannot connect to the Docker daemon\n",
        )

        with (
            patch.object(BUILD_DOCS.shutil, "which", return_value="/usr/bin/docker"),
            patch.object(BUILD_DOCS.subprocess, "run", return_value=completed_process),
        ):
            assert "daemon is unavailable" in BUILD_DOCS._local_library_runtime_error()

    def test_container_generation_forwards_active_docker_socket(self) -> None:
        completed_process = subprocess.CompletedProcess(
            ["docker", "run"],
            0,
            stdout="991\n",
            stderr="",
        )
        with (
            patch.dict(
                BUILD_DOCS.os.environ,
                {"DOCKER_HOST": "unix:///tmp/colima/docker.sock"},
            ),
            patch.object(BUILD_DOCS.sys, "platform", "linux"),
            patch.object(
                BUILD_DOCS.subprocess,
                "run",
                return_value=completed_process,
            ) as run,
        ):
            options = BUILD_DOCS._container_docker_options(
                image="hololink-docs:test",
                with_library_mdx=True,
            )

        run.assert_called_once()
        assert "-eDOCKER_HOST=unix:///var/run/docker.sock" in options
        assert "991" in options
        assert "/tmp/colima/docker.sock:/var/run/docker.sock" in options

    def test_colima_uses_daemon_visible_docker_socket(self) -> None:
        context_process = subprocess.CompletedProcess(
            ["docker", "context", "show"],
            0,
            stdout="colima\n",
            stderr="",
        )
        with (
            patch.object(BUILD_DOCS.sys, "platform", "darwin"),
            patch.object(
                BUILD_DOCS.subprocess, "run", return_value=context_process
            ) as run,
        ):
            assert BUILD_DOCS._active_docker_socket() == "/var/run/docker.sock"

        run.assert_called_once_with(
            ["docker", "context", "show"],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_container_reuse_does_not_forward_docker_socket(self) -> None:
        with patch.object(BUILD_DOCS.subprocess, "run") as run:
            options = BUILD_DOCS._container_docker_options(
                image="hololink-docs:test",
                with_library_mdx=False,
            )

        run.assert_not_called()
        assert options == []

    def test_generates_library_docs_locally_without_fern_auth(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "docs" / "user_guide"
            fern_dir = source / "fern"
            scripts = root / "docs" / "scripts"
            source.mkdir(parents=True)
            fern_dir.mkdir()
            scripts.mkdir(parents=True)
            fix_library_mdx = scripts / "fix_generated_library_mdx.py"
            fix_library_mdx.touch()
            args = SimpleNamespace(
                fern_dir=fern_dir,
                skip_lfs_pull=True,
                allow_lfs_pointers=False,
                with_library_mdx=True,
                publish=False,
                publish_preview=False,
                delete_preview_id=None,
                skip_fern_check=True,
                preview=False,
            )

            with (
                patch.object(BUILD_DOCS, "SOURCE", source),
                patch.object(BUILD_DOCS, "FIX_LIBRARY_MDX", fix_library_mdx),
                patch.object(BUILD_DOCS, "_fern_exe", return_value="/usr/bin/fern"),
                patch.object(BUILD_DOCS, "_fern_auth_token", return_value=None),
                patch.object(
                    BUILD_DOCS, "_checkout_commit", return_value="abc123def456"
                ),
                patch.object(
                    BUILD_DOCS, "_local_library_runtime_error", return_value=None
                ),
                patch.object(BUILD_DOCS, "_api_input_state", return_value={}),
                patch.object(
                    BUILD_DOCS,
                    "_run",
                    return_value=subprocess.CompletedProcess([], 0),
                ) as run,
            ):
                assert BUILD_DOCS.run_pipeline(args) == 0

            run.assert_called_once()
            command = run.call_args.args[0]
            keywords = run.call_args.kwargs
            assert command == ["/usr/bin/fern", "docs", "md", "generate", "--local"]
            assert keywords["cwd"] == fern_dir.resolve()
            assert keywords["check"] is False
            assert Path(keywords["env"]["TMPDIR"]).parent == source

    def test_remote_preview_requires_archive_before_auth_or_publication(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fern = root / "fern"
            fern.mkdir()
            args = SimpleNamespace(
                fern_dir=fern,
                skip_lfs_pull=True,
                allow_lfs_pointers=False,
                with_library_mdx=False,
                publish=False,
                publish_preview=True,
                delete_preview_id="owned-preview",
                skip_fern_check=True,
                preview=False,
            )
            with (
                patch.object(BUILD_DOCS, "SOURCE", root),
                patch.object(
                    BUILD_DOCS, "_missing_generated_api_titles", return_value=[]
                ),
                patch.object(BUILD_DOCS, "_check_api_source_stamp"),
                patch.object(BUILD_DOCS, "_require_fern_auth") as auth,
                patch.object(BUILD_DOCS, "_publish_remote_preview") as publish,
                patch.object(BUILD_DOCS, "_delete_remote_preview") as delete,
            ):
                self.assertEqual(BUILD_DOCS.run_pipeline(args), 1)
            auth.assert_not_called()
            publish.assert_not_called()
            delete.assert_not_called()

    def test_remote_preview_requires_real_apis(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fern = root / "fern"
            fern.mkdir()
            args = SimpleNamespace(
                fern_dir=fern,
                skip_lfs_pull=True,
                allow_lfs_pointers=False,
                with_library_mdx=False,
                publish=False,
                publish_preview=True,
                delete_preview_id=None,
                skip_fern_check=True,
                preview=False,
                preview_id="owned-preview",
                archive_dir=root / "archive",
            )
            with (
                patch.object(BUILD_DOCS, "SOURCE", root),
                patch.object(BUILD_DOCS, "_require_fern_auth") as auth,
                patch.object(BUILD_DOCS, "_publish_remote_preview") as publish,
            ):
                self.assertEqual(BUILD_DOCS.run_pipeline(args), 1)
            auth.assert_not_called()
            publish.assert_not_called()

    def test_remote_validation_failure_prevents_preview_deletion(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fern = root / "fern"
            fern.mkdir()
            args = SimpleNamespace(
                fern_dir=fern,
                skip_lfs_pull=True,
                allow_lfs_pointers=False,
                with_library_mdx=False,
                publish=False,
                publish_preview=True,
                delete_preview_id="owned-preview",
                skip_fern_check=True,
                preview=False,
                preview_id="owned-preview",
                archive_dir=root / "archive",
            )
            archive_module = SimpleNamespace(assemble=lambda *unused: fern)
            with (
                patch.dict("sys.modules", {"archive_hololink_docs": archive_module}),
                patch.object(BUILD_DOCS, "SOURCE", root),
                patch.object(
                    BUILD_DOCS, "_missing_generated_api_titles", return_value=[]
                ),
                patch.object(BUILD_DOCS, "_check_api_source_stamp"),
                patch.object(BUILD_DOCS, "_require_fern_auth", return_value=None),
                patch.object(BUILD_DOCS, "_fern_exe", return_value="fern"),
                patch.object(BUILD_DOCS, "_fern_assets_ok", return_value=True),
                patch.object(BUILD_DOCS, "_check_api_source_stamp"),
                patch.object(
                    BUILD_DOCS,
                    "_run",
                    side_effect=subprocess.CalledProcessError(1, ["fern", "check"]),
                ) as run,
                patch.object(BUILD_DOCS, "_publish_remote_preview") as publish,
                patch.object(BUILD_DOCS, "_delete_remote_preview") as delete,
            ):
                self.assertEqual(BUILD_DOCS.run_pipeline(args), 1)
            self.assertEqual(
                run.call_args.args[0], ["fern", "check", "--local", "--warnings"]
            )
            publish.assert_not_called()
            delete.assert_not_called()

    def test_source_stamp_detects_dirty_configured_input_and_changed_output(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            repo = Path(temporary)
            fern = repo / "docs/user_guide/fern"
            fern.mkdir(parents=True)
            headers = repo / "src/api"
            headers.mkdir(parents=True)
            header = headers / "api.hpp"
            header.write_text("class ReleaseAPI {};\n")
            (fern / "docs.yml").write_text(
                "libraries:\n  public-api:\n    input:\n      path: ../../../src/api\n    config:\n      doxyfile: ./api.Doxyfile\n"
            )
            (fern / "fern.config.json").write_text('{"version":"5.74.1"}')
            (fern / "api.Doxyfile").write_text("RECURSIVE = YES\n")
            (fern / "index.yml").write_text("navigation: []\n")
            normalizer = repo / "normalizer.py"
            normalizer.write_text("# reviewed normalizer\n")
            fix = repo / "postprocess.py"
            fix.write_text("# postprocess fixture\n")
            generated = fern / "generated"
            generated.mkdir()
            page = generated / "api.mdx"
            page.write_text("# ReleaseAPI\n")
            with (
                patch.object(BUILD_DOCS, "REPO", repo),
                patch.object(BUILD_DOCS, "FIX_LIBRARY_MDX", fix),
                patch.object(BUILD_DOCS, "NORMALIZE_LIBRARY_LINKS", normalizer),
                patch.object(
                    BUILD_DOCS.subprocess, "check_output", return_value="1" * 40
                ),
            ):
                BUILD_DOCS._write_api_source_stamp(fern)
                BUILD_DOCS._check_api_source_stamp(fern)
                header.write_text("class NextReleaseAPI {};\n")
                with self.assertRaisesRegex(ValueError, "inputs differ"):
                    BUILD_DOCS._check_api_source_stamp(fern)
                header.write_text("class ReleaseAPI {};\n")
                (fern / "index.yml").write_text("navigation: [changed]\n")
                with self.assertRaisesRegex(ValueError, "navigation changed"):
                    BUILD_DOCS._check_api_source_stamp(fern)
                (fern / "index.yml").write_text("navigation: []\n")
                normalizer.write_text("# substituted normalizer\n")
                with self.assertRaisesRegex(ValueError, "inputs differ"):
                    BUILD_DOCS._check_api_source_stamp(fern)
                normalizer.write_text("# reviewed normalizer\n")
                page.write_text("# Modified generated content\n")
                with self.assertRaisesRegex(ValueError, "pages changed"):
                    BUILD_DOCS._check_api_source_stamp(fern)

    def test_default_docker_dispatch_does_not_import_archive_or_yaml(self) -> None:
        original_import = __import__

        def guarded_import(name, *arguments, **keywords):
            if name in {"yaml", "archive_hololink_docs"}:
                raise AssertionError("Default Docker dispatch imported " + name)
            return original_import(name, *arguments, **keywords)

        with (
            patch(
                "sys.argv",
                [
                    str(SCRIPT),
                    "--archive-ref",
                    "a" * 40,
                    "--archive-repository",
                    "/local/archive-repository",
                    "--skip-library-mdx",
                ],
            ),
            patch("builtins.__import__", side_effect=guarded_import),
            patch.object(BUILD_DOCS, "_run_in_docker", return_value=0) as docker,
            patch.object(BUILD_DOCS, "run_pipeline") as native,
        ):
            self.assertEqual(BUILD_DOCS.main(), 0)
        self.assertEqual(docker.call_args.args[0].archive_ref, "a" * 40)
        native.assert_not_called()

    def test_native_execution_extracts_archive_before_pipeline(self) -> None:
        args = SimpleNamespace(
            archive_ref="a" * 40, archive_repository="/local/archive-repository"
        )
        extracted = Path("/local/prepared-v2.7")
        extract = Mock(return_value=extracted)
        archive_module = SimpleNamespace(extract_archive=extract)
        with (
            patch.dict("sys.modules", {"archive_hololink_docs": archive_module}),
            patch.object(
                BUILD_DOCS, "_run_pipeline_current", return_value=0
            ) as pipeline,
        ):
            self.assertEqual(BUILD_DOCS.run_pipeline(args), 0)
        self.assertEqual(args.archive_dir, extracted)
        self.assertEqual(
            extract.call_args.args[:2], (args.archive_repository, args.archive_ref)
        )
        pipeline.assert_called_once_with(args)

    def test_container_receives_ref_and_readonly_local_repository(self) -> None:
        with TemporaryDirectory(prefix="archive repository ") as temporary:
            repository = Path(temporary).resolve()
            args = SimpleNamespace(
                archive_ref="b" * 40, archive_repository=str(repository)
            )
            flags, mounts = BUILD_DOCS._archive_container_options(
                args, Path("/other/checkout")
            )
        self.assertEqual(
            flags, ["--archive-ref", "b" * 40, "--archive-repository", str(repository)]
        )
        self.assertEqual(mounts, [f"{repository}:{repository}:ro"])

    def test_container_token_and_parser_overrides_use_environment(self) -> None:
        fixture_token = "fixture-token-not-a-credential"
        fixture_parser = "registry.example.test/parser@sha256:" + "2" * 64
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(
                fern_dir=root / "fern",
                skip_lfs_pull=True,
                with_library_mdx=False,
                archive_dir=None,
                archive_ref=None,
                archive_repository=None,
                output_dir=None,
                allow_lfs_pointers=False,
                skip_library_mdx=True,
                skip_fern_check=True,
                preview=False,
                publish_preview=False,
                publish=False,
                preview_id=None,
                delete_preview_id=None,
                force=False,
                container_name="docs-test",
            )
            for parser in (None, " \t ", "  " + fixture_parser + "  "):
                environment = {"FERN_TOKEN": "  " + fixture_token + "  "}
                if parser is not None:
                    environment["FERN_CPP_PARSER_IMAGE"] = parser
                with (
                    self.subTest(parser=parser),
                    patch.dict(BUILD_DOCS.os.environ, environment, clear=True),
                    patch.object(BUILD_DOCS, "REPO", root),
                    patch.object(BUILD_DOCS, "DOCS_DIR", root),
                    patch.object(
                        BUILD_DOCS, "_ensure_docker_available", return_value=None
                    ),
                    patch.object(
                        BUILD_DOCS, "_build_docs_image", return_value="docs-test"
                    ),
                    patch.object(
                        BUILD_DOCS, "_container_docker_options", return_value=[]
                    ),
                    patch.object(BUILD_DOCS, "_mount_host_fern_dir"),
                    patch.object(
                        BUILD_DOCS.subprocess,
                        "run",
                        return_value=SimpleNamespace(returncode=0),
                    ) as run,
                    patch("builtins.print") as output,
                ):
                    self.assertEqual(BUILD_DOCS._run_in_docker(args), 0)
                command = run.call_args.args[0]
                self.assertIn("-eFERN_TOKEN", command)
                self.assertNotIn(fixture_token, " ".join(command))
                self.assertEqual(
                    run.call_args.kwargs["env"]["FERN_TOKEN"], fixture_token
                )
                self.assertNotIn(fixture_token, str(output.call_args_list))
                if parser and parser.strip():
                    self.assertIn("-eFERN_CPP_PARSER_IMAGE", command)
                    self.assertEqual(
                        run.call_args.kwargs["env"]["FERN_CPP_PARSER_IMAGE"],
                        fixture_parser,
                    )
                    self.assertNotIn(fixture_parser, " ".join(command))
                    self.assertNotIn(fixture_parser, str(output.call_args_list))
                else:
                    self.assertNotIn("-eFERN_CPP_PARSER_IMAGE", command)


ARCHIVE_SPEC = importlib.util.spec_from_file_location(
    "prepared_archive", SCRIPT.parent / "archive_hololink_docs.py"
)
ARCHIVE = importlib.util.module_from_spec(ARCHIVE_SPEC)
ARCHIVE_SPEC.loader.exec_module(ARCHIVE)


class PreparedGuideTestCase(TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = self.root / "repo"
        self.fern = self.repo / "docs/user_guide/fern"
        self.fern.mkdir(parents=True)
        self.guide = self.fern.parent
        self.header = self.repo / "src/emulation/api.hpp"
        self.header.parent.mkdir(parents=True)
        self.header.write_text("class PublicAPI {};\n")
        (self.fern / "docs.yml").write_text(
            "libraries:\n  hololink-emulation:\n    input:\n      path: ../../../src/emulation\n"
            "    output:\n      path: ./generated/api-reference/cpp/emulation\n"
            "    config:\n      doxyfile: ./emulation.Doxyfile\nversions:\n  - display-name: Archives\n    path: ./versions/archives.yml\n"
        )
        (self.fern / "versions").mkdir()
        (self.fern / "versions/archives.yml").write_text("navigation: []\n")
        (self.fern / "versions/archives.mdx").write_text(
            "# Authored archive selector\n"
        )
        (self.fern / "emulation.Doxyfile").write_text("INPUT = .\n")
        (self.fern / "fern.config.json").write_text('{"version":"5.74.1"}')
        (self.guide / "intro.mdx").write_text("# Original guide\n")
        (self.fern / "index.yml").write_text(
            "# Preserve original tracked bytes\nnavigation:\n"
            "  - section: Getting Started\n    contents:\n      - page: Introduction\n        path: ../intro.mdx\n"
            "  - section: API reference\n    contents:\n"
            "      - folder: ./generated/api-reference/cpp/emulation/hololink/namespaces/emulation\n"
            "        title: Emulation API\n        slug: emulation-api\n"
        )
        self.fixer = self.repo / "fixer.py"
        self.fixer.write_text("# reviewed fake fixer\n")
        (self.repo / ".gitignore").write_text("docs/user_guide/fern/generated/\n")
        for args in (
            ("init", "-q"),
            ("config", "user.name", "Fixture"),
            ("config", "user.email", "fixture@example.invalid"),
            ("config", "commit.gpgsign", "false"),
            ("add", "."),
            ("commit", "-qm", "source"),
        ):
            subprocess.run(
                ["git", "-C", str(self.repo), *args], check=True, capture_output=True
            )
        for patcher in (
            patch.object(BUILD_DOCS, "REPO", self.repo),
            patch.object(BUILD_DOCS, "SOURCE", self.guide),
            patch.object(BUILD_DOCS, "FIX_LIBRARY_MDX", self.fixer),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.tracked = {p: p.read_bytes() for p in self.guide.rglob("*") if p.is_file()}

    def generated(self):
        root = self.fern / "generated/api-reference/cpp/emulation"
        page = root / "hololink/namespaces/emulation/classes/PublicAPI.mdx"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text("# PublicAPI\n[Controller](../../../variables/i2cctrl)\n")
        variable = root / "hololink/variables/I2C_CTRL.mdx"
        variable.parent.mkdir(parents=True, exist_ok=True)
        variable.write_text("# I2C_CTRL\n")

    def arguments(self, output, generate=False):
        return SimpleNamespace(
            fern_dir=self.fern,
            skip_lfs_pull=True,
            allow_lfs_pointers=False,
            with_library_mdx=generate,
            publish=False,
            publish_preview=False,
            delete_preview_id=None,
            skip_fern_check=True,
            preview=False,
            output_dir=output,
        )

    def assert_source_preserved(self):
        self.assertEqual({p: p.read_bytes() for p in self.tracked}, self.tracked)
        self.assertEqual(
            subprocess.check_output(
                ["git", "-C", str(self.repo), "status", "--porcelain"]
            ),
            b"",
        )

    def test_source_only_generation_and_cached_reuse_leave_checkout_clean(self):
        calls = []

        def generate(command, **kwargs):
            calls.append(command)
            if command[:4] == ["fern", "docs", "md", "generate"]:
                self.generated()
            return subprocess.CompletedProcess(command, 0)

        first = self.root / "first"
        with (
            patch.object(BUILD_DOCS, "_fern_exe", return_value="fern"),
            patch.object(BUILD_DOCS, "_local_library_runtime_error", return_value=None),
            patch.object(BUILD_DOCS, "_run", side_effect=generate),
        ):
            self.assertEqual(BUILD_DOCS.run_pipeline(self.arguments(first, True)), 0)
        raw = ARCHIVE.inventory(self.fern / "generated")
        raw_stamp = json.loads(
            (self.fern / "generated" / BUILD_DOCS.API_SOURCE_STAMP).read_bytes()
        )
        self.assertIsNone(raw_stamp["navigation_transformation"])
        self.assertNotIn("raw_source_stamp_sha256", raw_stamp)
        self.assert_source_preserved()
        prepared = first / "user_guide/fern"
        BUILD_DOCS._check_api_source_stamp(prepared, source_fern_dir=self.fern)
        self.assertNotIn("libraries", ARCHIVE.load_yaml(prepared / "docs.yml"))
        second = self.root / "second"
        with patch.object(BUILD_DOCS, "_run") as run:
            self.assertEqual(BUILD_DOCS.run_pipeline(self.arguments(second)), 0)
            run.assert_not_called()
        self.assertEqual(ARCHIVE.inventory(first), ARCHIVE.inventory(second))
        self.assertEqual(ARCHIVE.inventory(self.fern / "generated"), raw)
        self.assert_source_preserved()

    def test_cached_apis_preserve_generation_commit_after_guide_only_edit(self):
        self.generated()
        BUILD_DOCS._write_api_source_stamp(self.fern)
        raw_path = self.fern / "generated" / BUILD_DOCS.API_SOURCE_STAMP
        raw = raw_path.read_bytes()
        original_commit = json.loads(raw)["source_commit"]
        (self.guide / "intro.mdx").write_text("# Updated authored guide\n")
        for args in (("add", "."), ("commit", "-qm", "Guide-only update")):
            subprocess.run(
                ["git", "-C", str(self.repo), *args], check=True, capture_output=True
            )
        self.tracked = {p: p.read_bytes() for p in self.tracked}
        prepared = BUILD_DOCS._prepare_user_guide(
            self.fern, self.root / "cached-new-guide", stamped=True
        )
        path = prepared / "generated" / BUILD_DOCS.API_SOURCE_STAMP
        data = json.loads(path.read_bytes())
        self.assertEqual(data["source_commit"], original_commit)
        self.assertEqual(raw_path.read_bytes(), raw)
        self.assertEqual(
            (prepared.parent / "intro.mdx").read_text(), "# Updated authored guide\n"
        )
        BUILD_DOCS._check_api_source_stamp(prepared, source_fern_dir=self.fern)
        data["source_commit"] = subprocess.check_output(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"], text=True
        ).strip()
        self.assertNotEqual(data["source_commit"], original_commit)
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "identity differs"):
            BUILD_DOCS._check_api_source_stamp(prepared, source_fern_dir=self.fern)
        self.assert_source_preserved()

    def test_tokenless_placeholders_exist_only_in_prepared_output(self):
        output = self.root / "placeholder-output"
        with (
            patch.object(BUILD_DOCS, "_fern_auth_token", return_value=None),
            patch.object(BUILD_DOCS, "_run") as run,
        ):
            self.assertEqual(BUILD_DOCS.run_pipeline(self.arguments(output)), 0)
            run.assert_not_called()
        self.assertFalse((self.fern / "generated").exists())
        self.assertTrue(
            list((output / "user_guide/fern/generated").rglob("_placeholder.mdx"))
        )
        self.assertNotIn(
            "libraries", ARCHIVE.load_yaml(output / "user_guide/fern/docs.yml")
        )
        copied_fern = output / "user_guide/fern"
        self.assertEqual(
            (copied_fern / "versions/archives.yml").read_bytes(),
            (self.fern / "versions/archives.yml").read_bytes(),
        )
        self.assertEqual(
            (copied_fern / "versions/archives.mdx").read_bytes(),
            (self.fern / "versions/archives.mdx").read_bytes(),
        )
        selected = ARCHIVE.load_yaml(copied_fern / "docs.yml")["versions"][0]["path"]
        self.assertTrue((copied_fern / selected).is_file())
        self.assert_source_preserved()

    def test_prepared_nav_stamp_and_config_tampering_are_rejected(self):
        self.generated()
        BUILD_DOCS._write_api_source_stamp(self.fern)
        prepared = BUILD_DOCS._prepare_user_guide(
            self.fern, self.root / "prepared", stamped=True
        )
        stamp_path = prepared / "generated" / BUILD_DOCS.API_SOURCE_STAMP
        original_stamp, original_nav = (
            stamp_path.read_bytes(),
            (prepared / "index.yml").read_bytes(),
        )
        for mutation in ("nav", "raw_identity", "configuration"):
            with self.subTest(mutation=mutation):
                stamp_path.write_bytes(original_stamp)
                (prepared / "index.yml").write_bytes(original_nav)
                if mutation == "nav":
                    (prepared / "index.yml").write_text("navigation: []\n")
                    data = json.loads(original_stamp)
                    data["navigation_sha256"] = BUILD_DOCS.hashlib.sha256(
                        (prepared / "index.yml").read_bytes()
                    ).hexdigest()
                    data["navigation_transformation"]["after_sha256"] = data[
                        "navigation_sha256"
                    ]
                    stamp_path.write_text(json.dumps(data))
                elif mutation == "raw_identity":
                    data = json.loads(original_stamp)
                    data["raw_source_stamp_sha256"] = "f" * 64
                    stamp_path.write_text(json.dumps(data))
                else:
                    (prepared / "docs.yml").write_bytes(
                        (self.fern / "docs.yml").read_bytes()
                    )
                with self.assertRaises(ValueError):
                    BUILD_DOCS._check_api_source_stamp(
                        prepared, source_fern_dir=self.fern
                    )
        self.assert_source_preserved()

    def test_importlib_builder_uses_its_sibling_helper_without_path_changes(self):
        scripts = self.repo / "docs/scripts"
        scripts.mkdir()
        (scripts / "build_hololink_docs.py").write_bytes(SCRIPT.read_bytes())
        (scripts / "archive_hololink_docs.py").write_bytes(
            (SCRIPT.parent / "archive_hololink_docs.py").read_bytes()
        )
        (scripts / "fix_generated_library_mdx.py").write_bytes(self.fixer.read_bytes())
        subprocess.run(
            ["git", "-C", str(self.repo), "add", "."], check=True, capture_output=True
        )
        subprocess.run(
            ["git", "-C", str(self.repo), "commit", "-qm", "Reviewed helper closure"],
            check=True,
            capture_output=True,
        )
        spec = importlib.util.spec_from_file_location(
            "detached_builder", scripts / "build_hololink_docs.py"
        )
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        self.generated()
        builder._write_api_source_stamp(self.fern)
        prepared = builder._prepare_user_guide(
            self.fern, self.root / "importlib-output", stamped=True
        )
        builder._check_api_source_stamp(prepared, source_fern_dir=self.fern)
        self.assertNotIn("libraries", ARCHIVE.load_yaml(prepared / "docs.yml"))

    def test_invalid_cache_and_output_overlap_fail_before_tool_or_copy(self):
        self.generated()
        BUILD_DOCS._write_api_source_stamp(self.fern)
        self.header.write_text("class ChangedAPI {};\n")
        with patch.object(BUILD_DOCS, "_run") as run:
            output = self.root / "invalid-cache"
            self.assertEqual(BUILD_DOCS.run_pipeline(self.arguments(output)), 1)
            self.assertFalse(output.exists())
            run.assert_not_called()
        for output in (self.guide, self.guide / "inside", self.repo):
            with self.subTest(output=output), patch.object(BUILD_DOCS, "_run") as run:
                self.assertEqual(
                    BUILD_DOCS.run_pipeline(self.arguments(output, True)), 1
                )
                run.assert_not_called()


if __name__ == "__main__":
    main()
