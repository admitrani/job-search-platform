import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from jobos_demo.demo import fixture_embedder, sample_profile
from jobos_demo.features import cached_vectors
from jobos_demo.lexical import TfidfIndex
from jobos_demo.market import build_market, merge_observations
from jobos_demo.ranking import EvalProfile, diversify, level_penalty, rank_profile
from jobos_demo.title import normalize_title
from jobos_demo.urls import canonicalize_job_url


def rows():
    return merge_observations(
        json.loads(
            (Path(__file__).resolve().parents[1] / "examples" / "jobs.json").read_text()
        )
    )


class NormalizationTests(unittest.TestCase):
    def test_tracking_variation_merges_observations(self):
        result = rows()
        self.assertEqual(len(result), 46)
        self.assertEqual(result[0]["sources"], {"example_board", "example_aggregator"})

    def test_query_identity_preserved(self):
        self.assertEqual(
            canonicalize_job_url(
                "HTTPS://EXAMPLE.TEST:443/jobs/?gh_jid=42&utm_campaign=x#section"
            ),
            "https://example.test/jobs?gh_jid=42",
        )
        self.assertNotEqual(
            canonicalize_job_url("https://example.test/jobs?gh_jid=1"),
            canonicalize_job_url("https://example.test/jobs?gh_jid=2"),
        )

    def test_title_keeps_seniority(self):
        self.assertEqual(
            normalize_title("  Senior  Data–Analyst "), "senior data-analyst"
        )
        self.assertNotEqual(
            normalize_title("Junior Data Analyst"),
            normalize_title("Senior Data Analyst"),
        )

    def test_tfidf_retrieval(self):
        index = TfidfIndex(
            ["python SQL analytics", "visual design typography", "SQL BI reporting"]
        )
        scores = index.scores("SQL analytics")
        self.assertGreater(scores[0], scores[2])
        self.assertEqual(scores[1], 0.0)


class RecommendationTests(unittest.TestCase):
    def test_incremental_cache_and_pruning(self):
        data = rows()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)

            def cached(items):
                return cached_vectors(
                    "body", items, path, model_name="fixture", embedder=fixture_embedder
                )

            original, first = cached(data)
            self.assertEqual(first["embedded"], 46)
            same, second = cached(data)
            np.testing.assert_equal(original, same)
            self.assertEqual(second["reused"], 46)
            data[0]["description"] += " additional SQL reporting"
            updated, third = cached(data)
            self.assertEqual(third["embedded"], 1)
            np.testing.assert_equal(updated[1:], original[1:])
            cached(data[1:])
            cache_file = next(path.glob("*.npz"))
            with np.load(cache_file, allow_pickle=False) as contents:
                self.assertEqual(len(contents["ids"]), 45)

    def test_stated_seniority_only(self):
        posting = {"display_seniority": "senior", "min_years_required": 6}
        self.assertGreater(level_penalty("junior", posting), 0)
        self.assertEqual(level_penalty("unspecified", posting), 0)
        self.assertGreater(
            level_penalty(
                "senior", {"display_seniority": "entry", "min_years_required": 0}
            ),
            0,
        )

    def test_ranking_on_fictional_data(self):
        with TemporaryDirectory() as tmp:
            market = build_market(
                rows(), Path(tmp), embedder=fixture_embedder, model_name="fixture"
            )
            ranked = rank_profile(
                sample_profile(), market, top=5, embed=fixture_embedder
            )
            self.assertEqual(len(set(ranked.order)), 5)
            self.assertIn(
                market.rows[ranked.order[0]]["job_id"],
                {"fiction-41", "fiction-42", "fiction-43", "fiction-44"},
            )
            self.assertLessEqual(
                max(
                    sum(
                        market.rows[x]["company"] == market.rows[y]["company"]
                        for y in ranked.order
                    )
                    for x in ranked.order
                ),
                2,
            )
            self.assertTrue(
                all(
                    market.rows[i]["display_seniority"]
                    in {"senior", "mid", "principal", "staff", "lead"}
                    for i in ranked.order
                )
            )
            self.assertEqual(
                rank_profile(EvalProfile(()), market, embed=fixture_embedder).order, []
            )

    def test_diversity_cap_when_alternatives_exist(self):
        with TemporaryDirectory() as tmp:
            market = build_market(
                rows(), Path(tmp), embedder=fixture_embedder, model_name="fixture"
            )
            scores = np.zeros(market.size)
            scores[[0, 3, 4]] = [1.0, 0.99, 0.98]
            ranked = diversify(list(range(market.size)), scores, market, top=5, mmr=0)
            self.assertEqual(
                sum(market.rows[i]["company"] == "Example A" for i in ranked), 2
            )
            self.assertEqual(diversify([], scores, market, top=5), [])


if __name__ == "__main__":
    unittest.main()
