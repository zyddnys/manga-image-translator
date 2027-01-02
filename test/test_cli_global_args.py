import unittest

from manga_translator.args import parse_args


class GlobalArgumentTests(unittest.TestCase):
    def test_gpu_flag_on_either_side_of_local(self):
        local = ["local", "-i", "."]
        for argv in (["--use-gpu", *local], [*local, "--use-gpu"]):
            with self.subTest(argv=argv):
                self.assertTrue(parse_args(argv).use_gpu)

    def test_options_on_both_sides(self):
        args = parse_args(["--batch-size", "4", "local", "-i", ".", "--verbose"])
        self.assertEqual(args.batch_size, 4)
        self.assertTrue(args.verbose)
        self.assertFalse(args.use_gpu)
