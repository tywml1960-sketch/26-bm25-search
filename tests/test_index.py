import tempfile
import unittest
from pathlib import Path

from bm25 import BM25Index, tokenize
from bm25.cli import main


def build() -> BM25Index:
    index = BM25Index()
    index.add("الفيديو محتاج كارت جرافيك قوي جدا")
    index.add("الموقع بيشتغل على كلاودفلير وبيقبل طلبات")
    index.add("البحث بيرجع المصادر جنب الرد")
    index.add("البحث في مستند رابع كمان")
    return index


class TestTokenizer(unittest.TestCase):
    def test_normalizes(self):
        self.assertEqual(tokenize("الإصدار"), ["الاصدار"])

    def test_drops_stopwords(self):
        self.assertNotIn("في", tokenize("الكتاب في البيت"))


class TestIndex(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            BM25Index(k1=0)
        with self.assertRaises(ValueError):
            BM25Index(b=2)

    def test_finds_right_document(self):
        results = build().search("كارت جرافيك")
        self.assertTrue(results)
        self.assertIn("جرافيك", results[0][2])

    def test_no_match(self):
        self.assertEqual(build().search("طبخة كشري"), [])

    def test_idf_rewards_rare_terms(self):
        # "البحث" appears in two documents, "جرافيك" in one, so the rarer term
        # must carry the larger idf.
        index = build()
        self.assertGreater(index.idf("جرافيك"), index.idf("البحث"))

    def test_scores_sorted(self):
        scores = [score for _, score, _ in build().search("الموقع كلاودفلير طلبات")]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_query(self):
        self.assertEqual(build().search(""), [])

    def test_save_and_load(self):
        index = build()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            index.save(path)
            restored = BM25Index.load(path)
        self.assertEqual(restored.search("كارت جرافيك")[0][2], index.search("كارت جرافيك")[0][2])


class TestCli(unittest.TestCase):
    def test_search_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "docs"
            folder.mkdir()
            (folder / "a.md").write_text("كارت جرافيك مطلوب للفيديو", encoding="utf-8")
            (folder / "b.md").write_text("البحث بيرجع المصادر", encoding="utf-8")
            self.assertEqual(main([str(folder), "جرافيك"]), 0)

    def test_no_results_exits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "docs"
            folder.mkdir()
            (folder / "a.md").write_text("نص بسيط", encoding="utf-8")
            self.assertEqual(main([str(folder), "طبخة"]), 1)

    def test_missing_folder(self):
        self.assertEqual(main(["/tmp/no-folder", "x"]), 2)


if __name__ == "__main__":
    unittest.main()
