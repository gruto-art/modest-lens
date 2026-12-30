"""The adult check must fail closed."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from lens import Track
def st(f, a): t = Track([0, 0, 1, 1]); t.f, t.a = f, a; return t.status
assert st([], []) == 'unknown'                                  # no face seen
assert st([5]*4, [40]*4) == 'unknown'                           # too few readings
assert st([5]*9, [16]*9) == 'unsure-age'                        # looks like a minor
assert st([5]*9, [23]*9) == 'unsure-age'                        # inside the error margin
assert st([5]*10, [30]*7+[15]*3) == 'unsure-age'                # readings disagree
assert st([5]*9, [32]*9) == 'covered'
assert st([-5]*9, [32]*9) == 'man'
t = Track([0, 0, 1, 1]); t.f = [2]*9; t.a = [32]*9; assert t.status == 'covered'
t.f = [-.7]*9; assert t.status == 'covered'                     # borderline reading: no blinking
t.a = [20]*9; assert t.status == 'unsure-age'                   # age is re-checked on every frame
print('gate ok')
