import numpy as np
from opencood.tools.idc_v4.outcome_openloop import turn_single_peer


def obj(i, hidden=True, peers=(9,), cav=False):
    return {'id': i, 'hidden': hidden, 'peers': peers, 'is_cav': cav}


def test_only_single_peer_hidden_cars_turn():
    lab = {'objects': [obj(1), obj(2, hidden=False), obj(3, peers=(8, 9)), obj(4)]}
    boxes = np.c_[np.arange(20.).reshape(4, 5)]
    yaw = lambda c: 0.2 if c is None else 1.5
    for system, turned in (('oracle_full_trk_rot', [0, 3]), ('oracle_full_trk_rotv', [0])):
        new = turn_single_peer(system, boxes, [1, 2, 3, 4], lab, yaw, {1}, None, 0.2, 2.0)
        d = new - boxes
        expect = np.zeros_like(d)
        expect[turned, 2] = -1.3
        assert np.allclose(d, expect)           # only the yaw changes, and the input is left alone
