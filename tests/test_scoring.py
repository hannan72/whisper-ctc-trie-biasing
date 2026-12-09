from biasing.scoring import BiasScore, align


def test_align_counts():
    ops = align("a b c d".split(), "a x c d e".split())
    assert [o[0] for o in ops] == ["ok", "sub", "ok", "ok", "ins"]
    assert [o[0] for o in align("a b c".split(), "a c".split())] == ["ok", "del", "ok"]
    assert align([], ["x"]) == [("ins", None, "x")]


def test_bias_split():
    s = BiasScore()
    # "kowloon" is the rare word and is misrecognised; "ferry" (a distractor) is inserted.
    s.add("take the boat to kowloon".split(), "take the ferry boat to cologne".split(),
          rare={"kowloon"}, bias_list={"kowloon", "ferry"})
    out = s.summary()
    assert s.b_words == 1 and s.u_words == 4
    assert s.b_err == 1 and s.u_err == 1          # substitution is B, distractor insertion is U
    assert out["listed_insertions"] == 1 and out["rare_recall"] == 0.0
    assert out["WER"] == 40.0 and out["U-WER"] == 25.0 and out["B-WER"] == 100.0

    s = BiasScore()
    s.add("to kowloon now".split(), "to kowloon uh now".split(), rare={"kowloon"})
    assert s.summary() == {"WER": 33.33, "U-WER": 50.0, "B-WER": 0.0, "rare_recall": 100.0,
                           "listed_insertions": 0, "ref_words": 3, "rare_words": 1}
