"""Check the proposed penalty and controls against hand-computed examples."""
import torch
from directional_loss import margin_loss
# Correct and weakened, correct and improved, wrong and weakened, wrong and improved.
y=torch.tensor([0,1,1,0])
c=torch.tensor([[.8,.2],[.25,.75],[.6,.4],[.3,.7]],requires_grad=True)
z=torch.tensor([[.4,.6],[.1,.9],[.9,.1],[.8,.2]],requires_grad=True)
expected={'directional':.16,'symmetric':.16+.0225+.09+.25,'ungated':.16+.09,
          'gated':.16+.0225,'boundary':.04}
for method,target in expected.items():
    z.grad=None
    loss=margin_loss(method,c,z,y)
    torch.testing.assert_close(loss,torch.tensor(target/4))
    loss.backward()
    assert c.grad is None
    if method=='directional':
        torch.testing.assert_close(z.grad,torch.tensor([[-.2,0],[0,0],[0,0],[0,0]]))
print('Five loss values, detached reference and directional gradients checked.')
w=torch.tensor([1.5,.75])
for method,expected in [('balanced',1.5*.16/4),('brier',(1.5*.36+.75*.01+.75*.81+1.5*.04)/4)]:
    value=margin_loss(method,c,z,y,w)
    torch.testing.assert_close(value,torch.tensor(expected))
print('Checked weighted follow-up losses.')
