"""The boundary baseline of tabletennis_g1's toolkit (framework/skilleval/toolkit.py rule 5): the toolkit used without
developing anything: the walker (FALCON) keeps the robot standing at home, no stroke, no service. It loses every point
(the receiver never returns, the server's undue-delay faults lose the match): the tools alone do not play table tennis
(builtin_players.Stand is the same program as a built-in player)."""


def act(state):
    return {"type": "walk", "v": [0.0, 0.0, 0.0]}
