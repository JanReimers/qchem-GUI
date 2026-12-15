"""qviz.cacheinfo: a run's integral-cache tallies, totalled over every place the record files them (D-REPORT-TREE-REVIEW D6)."""
import unittest

from qviz import cacheinfo


def _record():
    # The shapes a molecule's record has (lane B's layout): basis.cache in the build, the seed's fills at the build root, the
    # iterations' fills at the SCF run root, and a reference run that is not the run's.
    return {
        "water build@t0": {"basis": {"cache": {"overlapBytes": 4096.0, "overlapEntries": 1.0}},
                           "cache": {"kineticBytes": 4096.0, "kineticEntries": 1.0}},
        "water@t1": {"scf": {}, "cache": {"eri4DirectBytes": 524288.0, "eri4DirectEntries": 1.0, "densityMemoBytes": 0.0,
                                          "repulsion3CBytes": 0.0, "repulsion3CEntries": 1.0},
                     "gridPilot": {"reconvergences": [{"basis": {"cache": {"overlapBytes": 4096.0, "overlapEntries": 1.0}}}]}},
        "gridPilot reference (x + 8)@t2": {"reference": {"by": "gridPilot"}, "cache": {"overlapBytes": 1e9, "overlapEntries": 1.0}},
    }


class CacheInfo(unittest.TestCase):
    def test_every_place_in_run_order_and_no_reference_run(self):
        where = [w for w, _ in cacheinfo.caches(_record())]
        self.assertEqual(where, ["water build@t0 ▸ basis", "water build@t0", "water@t1",
                                 "water@t1 ▸ gridPilot ▸ reconvergences[0] ▸ basis"])

    def test_totals_sum_each_key_over_its_places(self):
        t = cacheinfo.totals(_record())
        self.assertEqual(t["overlapBytes"], 8192.0)      # the build's and the re-converged basis's, not the reference's 1e9
        self.assertEqual(t["overlapEntries"], 2.0)
        self.assertEqual(t["eri4DirectBytes"], 524288.0)

    def test_by_kind_splits_the_suffix(self):
        k = cacheinfo.by_kind(_record())
        self.assertEqual(k["eri4Direct"], {"Bytes": 524288.0, "Entries": 1.0})
        self.assertEqual(k["kinetic"]["Bytes"], 4096.0)

    def test_summary_names_the_total_the_kinds_and_an_unsized_table(self):
        s = cacheinfo.summary(_record())
        self.assertTrue(s.startswith("integral caches 0.5 MB in 4 place(s): eri4Direct 0.5 MB"), s)
        self.assertIn("filled with 0 bytes counted: repulsion3C", s)

    def test_a_gpw_runs_memo_depth_is_a_setting_not_a_table(self):
        rec = {"si build@t0": {"basis": {"cache": {"overlapBytes": 4096.0, "overlapEntries": 1.0, "memoDepth": 4}}},
               "si@t1": {"scf": {}, "cache": {"densityMemoBytes": 2097152.0, "gatherMemoBytes": 1048576.0}}}
        self.assertEqual(cacheinfo.memo_depth(rec), 4)
        self.assertNotIn("memoDepth", cacheinfo.by_kind(rec))
        s = cacheinfo.summary(rec)
        self.assertIn("densityMemo 2.0 MB", s)
        self.assertTrue(s.endswith("(replay memo depth 4)"), s)
        self.assertIsNone(cacheinfo.memo_depth(_record()))

    def test_a_peak_is_the_max_over_places_and_stays_out_of_the_total(self):
        rec = {"si@t1": {"cache": {"overlapBytes": 1048576.0, "overlapEntries": 1.0},
                         "cachePeak": {"densityProjectionBytes": 2097152.0},
                         "scf": [{"cachePeak": {"densityProjectionBytes": 3145728.0}},
                                 {"cachePeak": {"densityProjectionBytes": 1048576.0}}]}}
        self.assertEqual(cacheinfo.peaks(rec), {"densityProjectionBytes": 3145728.0})
        self.assertNotIn("densityProjectionBytes", cacheinfo.totals(rec))
        s = cacheinfo.summary(rec)
        self.assertTrue(s.startswith("integral caches 1.0 MB in 1 place(s): overlap 1.0 MB"), s)
        self.assertTrue(s.endswith("density projection memo peak 3.0 MB (transient, not in the total)"), s)
        self.assertEqual(cacheinfo.peaks(_record()), {})

    def test_no_record_says_so(self):
        self.assertIn("none recorded yet", cacheinfo.summary(None))
        self.assertIn("none recorded yet", cacheinfo.summary({"x@t": {"scf": {}}}))


if __name__ == "__main__":
    unittest.main()
