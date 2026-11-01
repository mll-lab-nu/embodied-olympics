"""The boundary baseline of tabletennis_g1's toolkit (framework/skilleval/toolkit.py rule 5): the toolkit used without
developing anything: the ready pose held (one joints command; no walking service since g1tt-10), no stroke, no service. It loses every point
(the receiver never returns, the server's undue-delay faults lose the match): the tools alone do not play table tennis
(builtin_players.Stand is the same program as a built-in player)."""


_sent = False


def act(state):
    """Hold the joint targets the point starts with (the ready pose) with one joints command, then nothing."""
    global _sent
    q = state.get("q_target") or []
    if _sent or len(q) != 29:
        return None
    _sent = True
    return {"type": "joints", "q": list(q)}
