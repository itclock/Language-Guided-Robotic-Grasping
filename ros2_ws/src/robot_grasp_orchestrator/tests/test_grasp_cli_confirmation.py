import io
import unittest

from robot_grasp_orchestrator.grasp_cli import confirm_exact_simulation_plan


class _TtyInput(io.StringIO):
    def isatty(self):
        return True


class _NonTtyInput(io.StringIO):
    def isatty(self):
        return False


class _InterruptedInput(_TtyInput):
    def readline(self, *args, **kwargs):
        raise KeyboardInterrupt


class InteractiveConfirmationTests(unittest.TestCase):
    def confirm(self, text, stream_type=_TtyInput):
        output = io.StringIO()
        accepted = confirm_exact_simulation_plan(stream_type(text), output)
        return accepted, output.getvalue()

    def test_y_and_uppercase_y_are_the_only_accepting_answers(self):
        for answer in ('y\n', 'Y\n'):
            with self.subTest(answer=answer):
                accepted, _ = self.confirm(answer)
                self.assertTrue(accepted)

    def test_n_empty_and_eof_cancel(self):
        for answer in ('n\n', 'N\n', '\n', ''):
            with self.subTest(answer=answer):
                accepted, output = self.confirm(answer)
                self.assertFalse(accepted)
                self.assertIn('Canceled:', output)

    def test_invalid_answer_reprompts_without_authorizing(self):
        accepted, output = self.confirm('yes\nmaybe\nn\n')
        self.assertFalse(accepted)
        self.assertEqual(output.count('Please enter y or n.'), 2)
        self.assertEqual(output.count('[y/N]:'), 3)

    def test_redirected_input_is_rejected_even_when_it_contains_y(self):
        accepted, output = self.confirm('y\n', _NonTtyInput)
        self.assertFalse(accepted)
        self.assertIn('interactive terminal', output)

    def test_keyboard_interrupt_cancels(self):
        accepted, output = self.confirm('', _InterruptedInput)
        self.assertFalse(accepted)
        self.assertIn('operator declined', output)


if __name__ == '__main__':
    unittest.main()
