#!/usr/bin/env python
# checks how defense-finder output is turned into the three evasion measures
#
# the one that needs the most care is the orphan methyltransferase. a
# methyltransferase that sits in a system with a restriction enzyme is part of
# a working restriction modification system, and the plasmid gains nothing from
# it. a methyltransferase on its own marks the plasmid's dna as already
# methylated without cutting anything, which is the thing we want to count. so
# a count that lumped the two together would be measuring the wrong thing, and
# these tests pin the difference down on tables built here by hand.

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import load

D = load("06_defence_features.py")


################## which part of a restriction modification system ##################


def test_rm_role_reads_the_gene_names():
    for name in ("MTase", "Type_I_MTase", "RM_Type_II_MTase", "HsdM", "DNA_methylase",
                 "Dam", "Dcm", "MTase_Type_III"):
        assert D.rm_role(name) == "mtase", name
    for name in ("REase", "Type_I_REase", "RM_Type_II_REase", "HsdR", "Res",
                 "restriction_endonuclease"):
        assert D.rm_role(name) == "rease", name
    # the specificity subunit is neither, and neither is anything unrelated
    for name in ("HsdS", "Specificity", "", "SduA"):
        assert D.rm_role(name) == "other", name


def test_model_set_comes_from_the_package_path():
    assert D.model_set("defense-finder-models/ADF/AntiRM") == "ADF"
    assert D.model_set("defense-finder-models/RM/RM_Type_II") == "RM"
    assert D.model_set("CasFinder/CAS_Class1") == "Cas"
    assert D.model_set("defense-finder-models/DefenseFinder/Gabija") == "DefenseFinder"
    assert D.model_set("") == "DefenseFinder"
    # windows path separators turn up in the model_fqn column on this laptop
    assert D.model_set(r"defense-finder-models\ADF\Ocr") == "ADF"


def test_anti_family_sorts_the_anti_defence_kinds():
    assert D.anti_family("AcrIF1") == "anti_crispr"
    assert D.anti_family("AntiCRISPR AcrIIA4") == "anti_crispr"
    assert D.anti_family("ArdA") == "anti_rm"
    assert D.anti_family("Ocr") == "anti_rm"
    assert D.anti_family("anti_restriction KlcA") == "anti_rm"
    assert D.anti_family("PsiB") == "anti_sos"
    assert D.anti_family("Tad1 anti Thoeris") == "anti_other"


################## the gene table ##################


def genes_frame(rows):
    # the column names defense-finder writes
    return pd.DataFrame(rows, columns=["replicon", "hit_id", "gene_name", "sys_id",
                                       "type", "subtype", "model_fqn", "activity"])


def test_classify_genes_puts_each_row_in_one_group():
    g = genes_frame([
        ["p1", "p1_1", "MTase", "p1_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p1", "p1_2", "REase", "p1_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p1", "p1_8", "ArdA", "p1_ADF_1", "AntiRM", "ArdA", "defense-finder-models/ADF/ArdA", "Antidefense"],
        ["p2", "p2_3", "MTase", "p2_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p2", "p2_9", "AcrIF1", "p2_ADF_1", "AntiCRISPR", "AcrIF1", "defense-finder-models/ADF/AcrIF1", "Antidefense"],
        ["p3", "p3_4", "Cas9", "p3_Cas_1", "CAS", "CAS_Class2", "CasFinder/CAS_Class2", "Defense"],
    ])
    out = D.classify_genes(g)
    assert list(out["group"]) == ["rm_mtase", "rm_rease", "anti_rm", "rm_mtase", "anti_crispr", "cas"]


def test_activity_column_is_enough_even_without_the_adf_package():
    # older output does not carry the package path, but it does say antidefense
    g = genes_frame([["p1", "p1_1", "Ocr", "s1", "AntiRM", "Ocr", "", "Antidefense"]])
    out = D.classify_genes(g)
    assert out["group"].iloc[0] == "anti_rm"


################## per plasmid, and the orphan methyltransferases ##################


def test_a_complete_system_is_not_counted_as_orphan():
    g = D.classify_genes(genes_frame([
        ["p1", "p1_1", "MTase", "p1_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p1", "p1_2", "REase", "p1_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
    ]))
    out = D.per_plasmid(g, ["p1"]).set_index("NUCCORE_ACC")
    assert out.loc["p1", "rm_complete_n"] == 1
    assert out.loc["p1", "orphan_mtase_n"] == 0
    assert out.loc["p1", "rm_mtase_n"] == 1
    assert out.loc["p1", "rm_rease_n"] == 1


def test_a_lone_methyltransferase_is_an_orphan():
    g = D.classify_genes(genes_frame([
        ["p2", "p2_3", "MTase", "p2_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
    ]))
    out = D.per_plasmid(g, ["p2"]).set_index("NUCCORE_ACC")
    assert out.loc["p2", "rm_complete_n"] == 0
    assert out.loc["p2", "orphan_mtase_n"] == 1


def test_one_complete_system_and_one_orphan_on_the_same_plasmid():
    g = D.classify_genes(genes_frame([
        ["p3", "p3_1", "MTase", "p3_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p3", "p3_2", "REase", "p3_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p3", "p3_9", "MTase", "p3_RM_2", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
    ]))
    out = D.per_plasmid(g, ["p3"]).set_index("NUCCORE_ACC")
    assert out.loc["p3", "rm_complete_n"] == 1
    assert out.loc["p3", "rm_mtase_n"] == 2
    assert out.loc["p3", "orphan_mtase_n"] == 1


def test_the_specificity_subunit_does_not_complete_a_system():
    # a type I system needs HsdM and HsdR. HsdM with HsdS alone is still a
    # methyltransferase with nothing to cut
    g = D.classify_genes(genes_frame([
        ["p4", "p4_1", "HsdM", "p4_RM_1", "RM", "RM_Type_I", "defense-finder-models/RM/RM_Type_I", "Defense"],
        ["p4", "p4_2", "HsdS", "p4_RM_1", "RM", "RM_Type_I", "defense-finder-models/RM/RM_Type_I", "Defense"],
    ]))
    out = D.per_plasmid(g, ["p4"]).set_index("NUCCORE_ACC")
    assert out.loc["p4", "rm_complete_n"] == 0
    assert out.loc["p4", "orphan_mtase_n"] == 1


def test_anti_defence_counts_add_up_by_family():
    g = D.classify_genes(genes_frame([
        ["p5", "p5_1", "ArdA", "s1", "AntiRM", "ArdA", "defense-finder-models/ADF/ArdA", "Antidefense"],
        ["p5", "p5_2", "Ocr", "s2", "AntiRM", "Ocr", "defense-finder-models/ADF/Ocr", "Antidefense"],
        ["p5", "p5_3", "AcrIF1", "s3", "AntiCRISPR", "AcrIF1", "defense-finder-models/ADF/AcrIF1", "Antidefense"],
        ["p5", "p5_4", "PsiB", "s4", "AntiSOS", "PsiB", "defense-finder-models/ADF/PsiB", "Antidefense"],
        ["p5", "p5_5", "Tad1", "s5", "AntiThoeris", "Tad1", "defense-finder-models/ADF/Tad1", "Antidefense"],
    ]))
    out = D.per_plasmid(g, ["p5"]).set_index("NUCCORE_ACC")
    assert out.loc["p5", "anti_rm_n"] == 2
    assert out.loc["p5", "anti_crispr_n"] == 1
    assert out.loc["p5", "anti_sos_n"] == 1
    assert out.loc["p5", "anti_other_n"] == 1
    assert out.loc["p5", "antidefence_n"] == 5
    assert "Ocr" in out.loc["p5", "antidefence_families"]


def test_a_plasmid_with_no_hits_is_a_row_of_zeros():
    g = D.classify_genes(genes_frame([
        ["p1", "p1_1", "MTase", "p1_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
    ]))
    out = D.per_plasmid(g, ["p1", "p_empty"]).set_index("NUCCORE_ACC")
    assert len(out) == 2
    for c in ("antidefence_n", "orphan_mtase_n", "rm_complete_n", "anti_rm_n", "cas_n"):
        assert out.loc["p_empty", c] == 0


def test_no_hits_at_all_still_gives_one_row_per_plasmid():
    out = D.per_plasmid(None, ["a", "b", "c"])
    assert list(out["NUCCORE_ACC"]) == ["a", "b", "c"]
    assert out["antidefence_n"].sum() == 0
    assert out["orphan_mtase_n"].sum() == 0


################## orphan methyltransferases, counted from every hit ##################


def hmmer_frame(rows):
    # the column names defense-finder uses in its hmmer hit table
    return pd.DataFrame(rows, columns=["hit_id", "replicon", "hit_pos", "hit_sequence_length",
                                       "gene_name", "i_eval", "hit_score", "hit_profile_cov",
                                       "hit_seq_cov", "hit_begin_match", "hit_end_match"])


def test_a_methyltransferase_outside_any_system_is_an_orphan():
    # this is the case the genes table never shows: defense-finder only names
    # a system when it finds the whole of it, so a lone methyltransferase is
    # in the hit table and nowhere else
    genes = D.classify_genes(genes_frame([]))
    hmmer = hmmer_frame([
        ["p1_4", "p1", "4", "300", "RM_Type_II__Type_II_MTases_FAM_1", "1e-40", "200", "0.9", "0.9", "1", "300"],
    ])
    out = D.orphan_mtases(hmmer, genes, ["p1"]).set_index("NUCCORE_ACC")
    assert out.loc["p1", "rm_mtase_hits_n"] == 1
    assert out.loc["p1", "orphan_mtase_n"] == 1


def test_a_methyltransferase_inside_a_complete_system_is_not_an_orphan():
    genes = D.classify_genes(genes_frame([
        ["p2", "p2_1", "MTase", "p2_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p2", "p2_2", "REase", "p2_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
    ]))
    hmmer = hmmer_frame([
        ["p2_1", "p2", "1", "300", "RM_Type_II__Type_II_MTases_FAM_1", "1e-40", "200", "0.9", "0.9", "1", "300"],
        ["p2_2", "p2", "2", "300", "RM_Type_II__Type_II_REase09", "1e-30", "150", "0.9", "0.9", "1", "300"],
    ])
    out = D.orphan_mtases(hmmer, genes, ["p2"]).set_index("NUCCORE_ACC")
    assert out.loc["p2", "rm_mtase_hits_n"] == 1
    assert out.loc["p2", "rm_rease_hits_n"] == 1
    assert out.loc["p2", "orphan_mtase_n"] == 0


def test_one_methyltransferase_in_a_system_and_one_on_its_own():
    genes = D.classify_genes(genes_frame([
        ["p3", "p3_1", "MTase", "p3_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
        ["p3", "p3_2", "REase", "p3_RM_1", "RM", "RM_Type_II", "defense-finder-models/RM/RM_Type_II", "Defense"],
    ]))
    hmmer = hmmer_frame([
        ["p3_1", "p3", "1", "300", "RM_Type_II__Type_II_MTases_FAM_1", "1e-40", "200", "0.9", "0.9", "1", "300"],
        ["p3_2", "p3", "2", "300", "RM_Type_II__Type_II_REase09", "1e-30", "150", "0.9", "0.9", "1", "300"],
        ["p3_9", "p3", "9", "280", "RM__Type_I_MTases_FAM_0", "1e-25", "120", "0.8", "0.8", "1", "280"],
    ])
    out = D.orphan_mtases(hmmer, genes, ["p3"]).set_index("NUCCORE_ACC")
    assert out.loc["p3", "rm_mtase_hits_n"] == 2
    assert out.loc["p3", "orphan_mtase_n"] == 1


def test_a_specificity_subunit_hit_is_not_counted_as_a_methyltransferase():
    genes = D.classify_genes(genes_frame([]))
    hmmer = hmmer_frame([
        ["p4_1", "p4", "1", "400", "RM__Type_I_S_04", "1e-20", "90", "0.7", "0.7", "1", "400"],
    ])
    out = D.orphan_mtases(hmmer, genes, ["p4"]).set_index("NUCCORE_ACC")
    assert out.loc["p4", "rm_mtase_hits_n"] == 0
    assert out.loc["p4", "orphan_mtase_n"] == 0


def test_plasmids_with_no_hits_get_zeros():
    out = D.orphan_mtases(None, None, ["a", "b"]).set_index("NUCCORE_ACC")
    assert out.loc["a", "orphan_mtase_n"] == 0
    assert out.loc["b", "rm_mtase_hits_n"] == 0
