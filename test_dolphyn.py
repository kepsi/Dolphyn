import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dolphyn"))
import dolphyn as D


def example_data():
    # Peptide IDs are "<wildtype>_<position>". 4 reactive, 8 not reactive.
    ids = ["wt%d_%d" % (wildtype, pos) for wildtype in range(4) for pos in range(3)]
    X = pd.DataFrame({"feature": range(12)}, index=ids)
    y = pd.Series([1, 0, 0] * 4, index=ids)
    return X, y


def test_balance_DS():
    X, y = example_data()
    X_bal, y_bal = D.balance_DS(X, y)
    assert y_bal.value_counts().to_dict() == {0: 4, 1: 4}
    assert list(X_bal.index) == list(y_bal.index)
    assert y_bal.index.is_unique


def test_train_test_split_wildtypes():
    X, y = example_data()
    X_train, X_test, y_train, y_test = D.train_test_split_wildtypes(X, y, test_size=0.25)
    assert len(X_train) == len(y_train) == 9
    assert len(X_test) == len(y_test) == 3
    train = {i.split("_")[0] for i in X_train.index}
    test = {i.split("_")[0] for i in X_test.index}
    assert not train & test


def test_kmer_features_of_protein():
    seq = "MKTAYIAKQRQISFVKSHFSRQ"
    k = 15
    feat = D.kmer_features_of_protein(seq, k)
    # One row per k-mer window, each counting what that window contains.
    assert len(feat) == len(seq) - k + 1
    for aa in "MKTAY":
        assert feat[aa].iloc[0] == seq[:k].count(aa)
        assert feat[aa].iloc[-1] == seq[-k:].count(aa)
    assert feat["MK"].iloc[0] == 1
    assert feat["MK"].iloc[-1] == 0


SEQ = ("MAISAYIGIPGSGKSYEAVYNVIIPAFTSGRRVVTNIYGLQKDKITERYPDATGEI"
       "IVVDNDDVLKADFFPFKG")


def write(path, text):
    path.write_text(text)
    return str(path)


def test_readProteinSequences_joins_wrapped_lines(tmp_path):
    faa = write(tmp_path / "wrapped.faa",
                ">p1\n%s\n%s\n\n>p2\n%s\n" % (SEQ[:40], SEQ[40:], SEQ))
    records = list(D.readProteinSequences(faa))
    assert records == [("p1", SEQ), ("p2", SEQ)]


def test_findEpitopes_is_unaffected_by_line_wrapping(tmp_path):
    flat = write(tmp_path / "flat.faa", ">p1\n%s\n" % SEQ)
    wrapped = write(tmp_path / "wrapped.faa", ">p1\n%s\n%s\n" % (SEQ[:40], SEQ[40:]))
    assert D.findEpitopes(protein_seq_file=flat, epitile_size=15) == \
        D.findEpitopes(protein_seq_file=wrapped, epitile_size=15)


def test_findEpitopes_skips_sequences_shorter_than_the_tile(tmp_path):
    faa = write(tmp_path / "short.faa", ">too_short\nMKTAYI\n>p1\n%s\n" % SEQ)
    epitopes = D.findEpitopes(protein_seq_file=faa, epitile_size=15)
    assert epitopes == D.findEpitopes(
        protein_seq_file=write(tmp_path / "flat.faa", ">p1\n%s\n" % SEQ),
        epitile_size=15)


def test_getPEDSTrainingSet_without_pkg_resources():
    feat, labs = D.getPEDSTrainingSet(15)
    assert len(feat) == len(labs) > 0
    assert set(labs.unique()) <= {0, 1}
    assert "sc_hydrophobic" in feat.columns


def test_getPEDSTrainingSet_reports_a_missing_tile_size():
    try:
        D.getPEDSTrainingSet(74)
    except FileNotFoundError as e:
        assert "74" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError")
