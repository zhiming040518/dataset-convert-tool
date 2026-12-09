"""Regression coverage for terminal editing and pasted dataset paths."""

import io
import os
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from dstool import cli, interactive

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
except ImportError:
    PromptSession = None


class PlainInputTests(unittest.TestCase):
    def test_redirected_input_uses_builtin_input(self):
        with patch.object(interactive.sys.stdin, "isatty", return_value=False):
            with patch("builtins.input", return_value="  中文 path  ") as read:
                self.assertEqual(interactive.read_input("path: ", is_path=True),
                                 "  中文 path  ")
                read.assert_called_once_with("path: ")

    def test_interrupts_are_not_swallowed_or_retried(self):
        for error in (EOFError, KeyboardInterrupt):
            with patch.object(interactive.sys.stdin, "isatty", return_value=False):
                with patch("builtins.input", side_effect=error) as read:
                    with self.assertRaises(error):
                        interactive.read_input("path: ", is_path=True)
                    read.assert_called_once()

    def test_pasted_quoted_paths_are_absolute(self):
        for quote in ('"', "'"):
            with patch.object(cli, "read_input", return_value=quote + "中文 path" + quote):
                self.assertEqual(cli._get_input_path("path: ", ""),
                                 os.path.abspath("中文 path"))

    def test_empty_optional_path_stays_empty(self):
        with patch.object(cli, "read_input", return_value="  "):
            self.assertEqual(cli._get_input_path("path: ", ""), "")
            self.assertEqual(cli._get_output_path("path: ", "relative"),
                             os.path.abspath("relative"))

    def test_home_and_command_line_paths_are_normalized(self):
        self.assertEqual(cli._absolute_path('"~/dataset"'),
                         os.path.abspath(os.path.expanduser("~/dataset")))
        source, output = cli._resolve_paths('"./源目录"', "'./输出目录'", "", "unused")
        self.assertEqual(source, os.path.abspath("./源目录"))
        self.assertEqual(output, os.path.abspath("./输出目录"))


@unittest.skipIf(PromptSession is None, "prompt-toolkit is not installed")
class TerminalEditingTests(unittest.TestCase):
    def setUp(self):
        self.old_sessions = interactive._sessions
        interactive._sessions = {}
        tty = types.SimpleNamespace(isatty=lambda: True)
        self.streams = patch.object(interactive, "sys", types.SimpleNamespace(
            stdin=tty, stdout=tty, stderr=io.StringIO()))
        self.streams.start()
        self.pipe_context = create_pipe_input()
        self.pipe = self.pipe_context.__enter__()
        self.sessions = patch("prompt_toolkit.PromptSession", side_effect=lambda **kwargs:
                              PromptSession(input=self.pipe, output=DummyOutput(), **kwargs))
        self.sessions.start()

    def tearDown(self):
        self.sessions.stop()
        self.pipe_context.__exit__(None, None, None)
        self.streams.stop()
        interactive._sessions = self.old_sessions

    def read(self, keys, is_path=True):
        # History loads and completion runs on the application's event loop.
        # Send after startup, and leave Tab time to finish before Enter.
        def send():
            for text in keys.split("\t")[:-1]:
                self.pipe.send_text(text + "\t")
                time.sleep(0.3)
            self.pipe.send_text(keys.split("\t")[-1])

        timer = threading.Timer(0.1, send)
        timer.start()
        try:
            return interactive.read_input("path: ", is_path=is_path)
        finally:
            timer.join()

    def test_left_and_right_edit_inside_a_unicode_path(self):
        # Move left twice, insert x, move right, then insert y.
        self.assertEqual(self.read("中文/abcd\x1b[D\x1b[Dx\x1b[Cy\r"),
                         "中文/abxcyd")

    def test_up_recalls_history_and_down_restores_current_line(self):
        self.assertEqual(self.read("first path\r"), "first path")
        self.assertEqual(self.read("\x1b[A\r"), "first path")
        self.assertEqual(self.read("second path\x1b[A\x1b[B\r"), "second path")

    def test_paths_and_other_answers_have_separate_history(self):
        self.read("dataset path\r")
        self.read("yes\r", is_path=False)
        self.assertEqual(self.read("\x1b[A\r"), "dataset path")
        self.assertEqual(self.read("\x1b[A\r", is_path=False), "yes")

    def test_tab_completes_a_quoted_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "中文 folder")
            os.mkdir(path)
            text = '"' + os.path.join(directory, "中文")
            self.assertEqual(self.read(text + "\t\r"), '"' + path)


if __name__ == "__main__":
    unittest.main()
