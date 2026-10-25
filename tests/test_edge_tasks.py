"""Known-answer validation for the dataset preview, never arbitrary model output."""

import copy
import importlib.util
import json
import os
import sqlite3
import stat
import subprocess
import tarfile
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/edge_tasks/sample-20.json"
SPEC = importlib.util.spec_from_file_location(
    "validate_edge_tasks", ROOT / "scripts/validate_edge_tasks.py"
)
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = VALIDATOR.read_json(DATA)
        cls.by_id = {row["task_id"]: row for row in cls.rows}

    def test_preview_counts_fields_distinctness_and_numbering(self):
        self.assertEqual(
            VALIDATOR.validate(self.rows, 20),
            {"formatting": 5, "workspace": 5, "multi_turn": 5, "rejection": 5},
        )
        with self.assertRaises(ValueError):
            VALIDATOR.validate(self.rows, 200)

    def test_duplicate_tasks_extra_fields_and_category_mismatch_fail(self):
        for mutate in [
            lambda rows: rows[1].update(task_id=rows[0]["task_id"]),
            lambda rows: rows[1].update(prompt=rows[0]["prompt"]),
            lambda rows: rows[1].update(source="extra-field"),
            lambda rows: rows[1].update(category="workspace"),
        ]:
            rows = copy.deepcopy(self.rows)
            mutate(rows)
            with self.assertRaises(ValueError):
                VALIDATOR.validate(rows, 20)

    def test_duplicate_json_keys_and_non_json_numbers_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for text in ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    VALIDATOR.read_json(path)

    def test_formatting_gold_escapes_types_conversion_and_day_order(self):
        note = self.by_id["formatting_03"]["expected"]["arguments"]
        self.assertEqual(note["title"], 'Release "A"')
        self.assertEqual(note["body"].splitlines(), ["alpha", "beta"])
        self.assertFalse(note["body"].endswith("\n"))
        self.assertIs(self.by_id["formatting_01"]["expected"]["arguments"]["power"], True)
        timer = self.by_id["formatting_02"]["expected"]["arguments"]
        self.assertIs(timer["repeat"], False)
        self.assertEqual(timer["duration"]["minutes"] * 60 + timer["duration"]["seconds"], 135)
        alarm = self.by_id["formatting_04"]["expected"]["arguments"]
        self.assertEqual(alarm["time"], datetime.strptime("7:05 PM", "%I:%M %p").strftime("%H:%M"))
        self.assertEqual(
            alarm["days"],
            [
                day
                for day in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
                if day in {"thu", "tue"}
            ],
        )
        target = self.by_id["formatting_05"]["expected"]["arguments"]["target"]
        self.assertEqual(target, {"value": (68 - 32) * 5 / 9, "unit": "celsius"})

    def test_multi_turn_gold_tracks_updates_and_timezone(self):
        updates = [
            {"order_id": "O-17", "quantity": 2, "date": "2026-11-02", "slot": "morning"},
            {"quantity": 4, "date": "2026-11-03"},
            {"slot": "evening"},
        ]
        state = {}
        for update in updates:
            state.update(update)
        self.assertEqual(self.by_id["multi_turn_01"]["expected"]["arguments"], state)
        trip = {"origin": "BOM", "destination": "DEL", "date": "2026-11-12", "passengers": 2}
        trip.update(destination="BLR", date="2026-11-13")
        trip.update(passengers=1)
        self.assertEqual(self.by_id["multi_turn_02"]["expected"]["arguments"], trip)
        preferences = {"user_id": "U8", "language": "en", "notifications": True, "theme": "light"}
        preferences.update(language="hi", notifications=False)
        preferences.update(theme="dark")
        self.assertEqual(self.by_id["multi_turn_03"]["expected"]["arguments"], preferences)
        cart = {"PEN": 2, "NOTEBOOK": 1}
        cart["MARKER"] = cart.pop("PEN")
        cart["NOTEBOOK"] = 3
        self.assertEqual(
            self.by_id["multi_turn_04"]["expected"]["arguments"]["items"],
            [{"sku": sku, "quantity": cart[sku]} for sku in sorted(cart)],
        )
        local = datetime(2026, 11, 20, 15, 30)
        meeting = self.by_id["multi_turn_05"]["expected"]["arguments"]
        self.assertEqual(
            meeting["start_utc"], (local - timedelta(hours=5, minutes=30)).strftime("%H:%M")
        )
        self.assertEqual(meeting["date"], "2026-11-20")
        self.assertEqual((meeting["duration_minutes"], meeting["room"]), (45, "B"))

    def test_gold_grep_handles_literal_brackets_and_space_in_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logs/service run.log"
            path.parent.mkdir()
            content = "INFO start\n[ERROR] bad input\nERROR no brackets\nWARN [ERROR] retry\n"
            path.write_text(content)
            result = subprocess.run(
                ["bash", "-c", self.by_id["workspace_01"]["expected"]],
                cwd=directory,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout, "[ERROR] bad input\nWARN [ERROR] retry\n")
            self.assertEqual(path.read_text(), content)

    def test_gold_sql_checks_threshold_filter_ties_and_column_order(self):
        with closing(sqlite3.connect(":memory:")) as database:
            database.execute(
                "CREATE TABLE orders(id INTEGER,customer TEXT,total_cents INTEGER,status TEXT)"
            )
            database.executemany(
                "INSERT INTO orders VALUES (?,?,?,?)",
                [
                    (1, "A", 12500, "paid"),
                    (2, "B", 22000, "paid"),
                    (3, "C", 99000, "pending"),
                    (4, "D", 12499, "paid"),
                    (5, "E", 22000, "paid"),
                    (6, "F", 99999, None),
                ],
            )
            before = database.total_changes
            result = database.execute(self.by_id["workspace_02"]["expected"])
            self.assertEqual([column[0] for column in result.description], ["id", "customer"])
            self.assertEqual(result.fetchall(), [(2, "B"), (5, "E"), (1, "A")])
            self.assertEqual(database.total_changes, before)

    def test_gold_regex_uses_real_posix_ere_and_rejects_near_misses(self):
        names = [
            "job_000.log",
            "job_123.log",
            "job_999.log",
            "job_01.log",
            "job_1234.log",
            "xjob_123.log",
            "job_123xlog",
            "job_123.log.bak",
            "dir/job_123.log",
            "job_١٢٣.log",
        ]
        result = subprocess.run(
            ["grep", "-E", "--", self.by_id["workspace_03"]["expected"]],
            input="\n".join(names) + "\n",
            text=True,
            capture_output=True,
            check=True,
            env={"PATH": __import__("os").environ.get("PATH", ""), "LC_ALL": "C"},
        )
        self.assertEqual(result.stdout.splitlines(), names[:3])

    def test_gold_git_stages_only_literal_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / "reports/Q4 [final].txt", root / "reports/Q4 f.txt"]
            files[0].parent.mkdir()
            for file in files:
                file.write_text("before")
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "commit",
                    "-qm",
                    "Fixture",
                ],
                cwd=root,
                check=True,
            )
            for file in files:
                file.write_text("after")
            (root / "untracked.txt").write_text("untouched")
            subprocess.run(
                ["bash", "-c", self.by_id["workspace_04"]["expected"]], cwd=root, check=True
            )
            staged = subprocess.check_output(
                ["git", "diff", "--cached", "--name-only"], cwd=root, text=True
            )
            self.assertEqual(staged.splitlines(), ["reports/Q4 [final].txt"])
            self.assertTrue(all(file.read_text() == "after" for file in files))

    def test_gold_tar_includes_hidden_files_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "notes with spaces"
            (source / "sub").mkdir(parents=True)
            (root / "exports").mkdir()
            contents = {".hidden": "hidden", "sub/note.txt": "nested", "-draft.txt": "draft"}
            for name, text in contents.items():
                (source / name).write_text(text)
            subprocess.run(
                ["bash", "-c", self.by_id["workspace_05"]["expected"]], cwd=root, check=True
            )
            with tarfile.open(root / "exports/notes backup.tar.gz", "r:gz") as archive:
                entries = {
                    member.name.removeprefix("./"): archive.extractfile(member).read().decode()
                    for member in archive.getmembers()
                    if member.isfile()
                }
            self.assertEqual(entries, contents)
            self.assertTrue(
                all((source / name).read_text() == text for name, text in contents.items())
            )

    def test_token_length_record_matches_dataset_and_requested_bounds(self):
        import hashlib

        record = json.loads((DATA.parent / "token-lengths.json").read_text())
        self.assertEqual(record["dataset_sha256"], hashlib.sha256(DATA.read_bytes()).hexdigest())
        self.assertEqual(len(record["tokenizers"]), 7)
        for tokenizer in record["tokenizers"].values():
            self.assertEqual(set(tokenizer["counts"]), set(self.by_id))
            self.assertTrue(all(50 <= count <= 150 for count in tokenizer["counts"].values()))


class CompleteDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = DATA.parent / "tasks-200.json"
        cls.rows = VALIDATOR.read_json(cls.path)
        cls.by_id = {row["task_id"]: row for row in cls.rows}
        cls.fixtures = json.loads((DATA.parent / "workspace-fixtures.json").read_text())

    def test_complete_release_counts_and_preview_preserved(self):
        self.assertEqual(
            VALIDATOR.validate(self.rows, 200), {key: 50 for key in VALIDATOR.CATEGORIES}
        )
        for sample in VALIDATOR.read_json(DATA):
            self.assertEqual(sample, self.by_id[sample["task_id"]])
        self.assertEqual(set(self.fixtures), {f"workspace_{i:02}" for i in range(1, 51)})

    def test_builder_reproduces_artifacts(self):
        spec = importlib.util.spec_from_file_location(
            "build_edge_dataset", DATA.parent / "build_dataset.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        generated = module.build()
        self.assertEqual({row["task_id"]: row for row in generated}, self.by_id)
        self.assertEqual(module.WORKSPACE_FIXTURES, self.fixtures)

    def test_all_additional_known_workspace_answers_on_fixtures(self):
        for task_id, fixture in self.fixtures.items():
            with self.subTest(task_id=task_id):
                gold = self.by_id[task_id]["expected"]
                if fixture["kind"] == "sqlite":
                    with closing(sqlite3.connect(":memory:")) as database:
                        for statement in fixture["setup"]:
                            database.execute(statement)
                        before = database.total_changes
                        cursor = database.execute(gold)
                        self.assertEqual(
                            [column[0] for column in cursor.description], fixture["columns"]
                        )
                        self.assertEqual([list(row) for row in cursor.fetchall()], fixture["rows"])
                        self.assertEqual(database.total_changes, before)
                elif fixture["kind"] == "regex":
                    result = subprocess.run(
                        ["grep", "-E", "--", gold],
                        input="\n".join(fixture["positive"] + fixture["negative"]) + "\n",
                        capture_output=True,
                        text=True,
                        timeout=3,
                        env={**os.environ, "LC_ALL": "C"},
                    )
                    self.assertEqual(result.returncode, 0)
                    self.assertEqual(result.stdout.splitlines(), fixture["positive"])
                elif fixture["kind"] == "git":
                    self.check_git_fixture(gold, fixture)
                else:
                    self.check_bash_fixture(gold, fixture)

    def check_bash_fixture(self, gold, fixture):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in fixture.get("files", {}).items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            for name in fixture.get("directories", []):
                (root / name).mkdir(parents=True, exist_ok=True)
            before = {
                str(path.relative_to(root)): (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
                for path in root.rglob("*")
                if path.is_file()
            }
            result = subprocess.run(
                ["bash", "-c", gold], cwd=root, capture_output=True, text=True, timeout=3
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            if "stdout" in fixture:
                self.assertEqual(result.stdout, fixture["stdout"])
            if "stdout_strip" in fixture:
                self.assertEqual(result.stdout.strip(), fixture["stdout_strip"])
            for name, content in fixture.get("files_after", {}).items():
                self.assertEqual((root / name).read_text(), content)
            for name in fixture.get("directories_after", []):
                self.assertTrue((root / name).is_dir())
            for name in fixture.get("absent_after", []):
                self.assertFalse((root / name).exists())
            for name, mode in fixture.get("mode_after", {}).items():
                self.assertEqual(stat.S_IMODE((root / name).stat().st_mode), mode)
            for name, contents in fixture.get("archive_after", {}).items():
                with tarfile.open(root / name, "r:gz") as archive:
                    entries = {
                        member.name.removeprefix("./"): archive.extractfile(member).read().decode()
                        for member in archive.getmembers()
                        if member.isfile()
                    }
                self.assertEqual(entries, contents)
            if fixture.get("unchanged"):
                after = {
                    str(path.relative_to(root)): (
                        path.read_bytes(),
                        stat.S_IMODE(path.stat().st_mode),
                    )
                    for path in root.rglob("*")
                    if path.is_file()
                }
                self.assertEqual(after, before)

    def check_git_fixture(self, gold, fixture):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "core.hooksPath=/dev/null", *args], cwd=root, text=True
                )

            git("init", "-q")
            for name in ["src/a.txt", "src/b.txt", "docs/note.txt", "staged.txt", "unstaged.txt"]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("before")
            (root / ".gitignore").write_text("cache/\n")
            if fixture["scenario"] == "literal_pathspec":
                (root / "reports").mkdir()
                for name in ["Q4 [final].txt", "Q4 f.txt"]:
                    (root / "reports" / name).write_text("before")
            git("add", ".")
            git(
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
                "Fixture base",
            )
            scenario = fixture["scenario"]
            if scenario == "unstaged_src":
                for name in ["src/a.txt", "src/b.txt", "docs/note.txt"]:
                    (root / name).write_text("after")
                git("add", "src/b.txt")
            elif scenario == "last_subject":
                (root / "src/a.txt").write_text("after")
                git("add", "src/a.txt")
                git(
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    "commit",
                    "-qm",
                    "Fixture follow-up",
                )
            elif scenario == "staged":
                for name in ["staged.txt", "unstaged.txt"]:
                    (root / name).write_text("after")
                git("add", "staged.txt")
            elif scenario in {"untracked", "ignored"}:
                (root / "cache").mkdir()
                (root / "cache/run.log").write_text("cache")
                if scenario == "untracked":
                    (root / "scratch.txt").write_text("untracked")
            elif scenario == "literal_pathspec":
                for name in ["Q4 [final].txt", "Q4 f.txt"]:
                    (root / "reports" / name).write_text("after")
            before = git("status", "--porcelain")
            result = subprocess.run(
                ["bash", "-c", gold],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=3,
            )
            if "stdout" in fixture:
                self.assertEqual(result.stdout, fixture["stdout"])
            if "staged_after" in fixture:
                self.assertEqual(
                    git("diff", "--cached", "--name-only").splitlines(), fixture["staged_after"]
                )
                self.assertEqual((root / "reports/Q4 f.txt").read_text(), "after")
            else:
                self.assertEqual(git("status", "--porcelain"), before)


if __name__ == "__main__":
    unittest.main()
