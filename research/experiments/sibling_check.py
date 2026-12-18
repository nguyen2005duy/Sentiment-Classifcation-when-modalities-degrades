from veto_match import analyze,R,pd
from veto_check import verify
pd.DataFrame(analyze('sibling')).to_csv(R/'sibling_match.csv',index=False)
verify('sibling')
