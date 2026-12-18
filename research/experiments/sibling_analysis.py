from veto_analysis import run,R,pd
from veto_boot import one
run(['sibling'],'sibling')
out=pd.DataFrame(one('sibling'))
out.to_csv(R/'sibling_boot.csv',index=False)
print(out.query("condition=='speech' and control in ['equal','simple']").round(3).to_string(index=False))
