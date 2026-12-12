import math
import pytest
import torch
from leapquant.bch import Transform, Boundary, Window, fwht, signs, pack, unpack
from leapquant.study.bch_calibration import project, objective_gradient, solve, gamma_from_rho


def transform(k=8,v=32,h=2,rotate=True):
    gen=torch.Generator().manual_seed(81)
    wk,wv=(torch.randn(h,d,generator=gen).mul(.2).exp() for d in (k,v))
    return Transform(wk,wv,*signs(3,h,k,v),rotate=rotate)


def test_nonsymmetric_rotation_and_rng():
    rng=torch.random.get_rng_state().clone(); t=transform(); assert torch.equal(rng,torch.random.get_rng_state())
    x=torch.arange(8.).expand(2,8)
    assert not torch.allclose(fwht(x)*t.sk,fwht(x*t.sk))
    s=torch.randn(2,2,8,32); z=t.forward(s)
    torch.testing.assert_close(t.inverse(z),s,atol=2e-6,rtol=2e-6)
    q=torch.randn(2,2,8)
    torch.testing.assert_close(t.read(z,q),(q.unsqueeze(-2)@s).squeeze(-2),atol=4e-6,rtol=3e-6)


def test_quantizer_zeros_ties_nibbles():
    codes=torch.arange(-8,8).reshape(2,8)
    assert torch.equal(unpack(pack(codes)),codes.float())
    t=Transform(torch.ones(1,2),torch.ones(1,32),*signs(0,1,2,32),False)
    c=Boundary(torch.zeros(1,1,2,32),t)
    assert c.codes.dtype==torch.uint8 and c.codes.shape[-1]==16
    assert bool((c.scale==1).all()) and bool((c.codes==0).all())
    s=torch.zeros(1,1,2,32); s[...,0]=7; s[...,1:5]=torch.tensor([.5,1.5,2.5,-.5])
    c=Boundary(s,t)
    assert unpack(c.codes)[0,0,0,:5].tolist()==[7,0,2,2,0]


@pytest.mark.parametrize('p',[1,8,16])
@pytest.mark.parametrize('rotate',[False,True])
@pytest.mark.parametrize('batch',[1,2,4])
def test_independent_dense_window(p,rotate,batch):
    gen=torch.Generator().manual_seed(123)
    t=transform(rotate=rotate); s=torch.randn(batch,2,8,32,generator=gen)*.1
    w=Window(t,p); w.start(s)
    # Independent recurrence with explicit inverse boundary only each p steps.
    s=Boundary(s,t).restore()
    for i in range(2*p+3):
        q,k=(torch.randn(batch,2,8,generator=gen)*.2 for _ in range(2))
        v=torch.randn(batch,2,32,generator=gen); g=torch.full((batch,2),-1000. if i==4 else -.2)
        beta=torch.full((batch,2),.4)
        a=s*g.exp()[...,None,None]
        u=beta[...,None]*(v-torch.einsum('bhkv,bhk->bhv',a,k))
        s=a+k[...,None]*u[...,None,:]
        expected=torch.einsum('bhkv,bhk->bhv',s,q)
        out=w.step(q,k,v,g,beta)
        torch.testing.assert_close(out,expected,atol=3e-6,rtol=2e-5)
        if (i+1)%p==0: s=Boundary(s,t).restore()
        torch.testing.assert_close(w.materialize(),s,atol=4e-6,rtol=3e-5)
    assert w.pending==(2*p+3)%p and w.boundaries==1+(2*p+3)//p
    assert not any(isinstance(v,torch.Tensor) and v.ndim==4 for v in vars(w).values())
    assert sum(w.components().values())==w.bytes()[0]


def test_projection_gradient_solver():
    z=torch.tensor([[100.,-2.,-20.],[8.,7.,-5.]],dtype=torch.float64)
    p=project(z); assert float(p.sum(-1).abs().max())<1e-9
    assert float(p.abs().max())<=2*math.log(20)
    E=torch.tensor([[[1.,4.],[2.,3.]]],dtype=torch.float64)
    B=torch.tensor([[2.,.3]],dtype=torch.float64); M=torch.tensor([[.2,3.]],dtype=torch.float64)
    x=torch.tensor([[.2,-.2]],dtype=torch.float64);y=x*.4
    f,g,k=objective_gradient(E,B,M,x,y)
    for axis in range(2):
        for i in range(2):
            delta=torch.zeros_like(x);delta[0,i]=1e-6
            hi=objective_gradient(E,B,M,x+delta if axis==0 else x,y+delta if axis else y)[0]
            lo=objective_gradient(E,B,M,x-delta if axis==0 else x,y-delta if axis else y)[0]
            torch.testing.assert_close((hi-lo)/2e-6,(g if axis==0 else k)[:,i],atol=1e-8,rtol=1e-7)
    wk,wv,reports=solve(E,B,M)
    assert reports[0]['success'] and reports[0]['residual']<=1e-5
    assert reports[0]['final_objective']<reports[0]['initial_objective']
    # Independent feasible grid oracle (x=[a,-a], y=[b,-b]).
    grid=torch.linspace(-3,3,121,dtype=torch.float64)
    a,b=torch.meshgrid(grid,grid,indexing='ij')
    xx=torch.stack((a.flatten(),-a.flatten()),-1);yy=torch.stack((b.flatten(),-b.flatten()),-1)
    fgrid=objective_gradient(E.expand(len(xx),-1,-1),B.expand(len(xx),-1),M.expand(len(xx),-1),xx,yy)[0]
    assert reports[0]['final_objective']<=float(fgrid.min())+1e-8


def test_solver_active_zero_degenerate_and_refit():
    E=torch.ones(3,2,2,dtype=torch.float64)
    E[1]=torch.tensor([[1.,0.],[0.,2.]])
    E[2]=0
    B=torch.tensor([[1e20,1e-20],[2.,0.],[1.,1.]],dtype=torch.float64)
    M=torch.tensor([[1e-20,1e20],[0.,1.],[1.,1.]],dtype=torch.float64)
    wk,wv,r=solve(E,B,M)
    assert all(s['success'] for s in r)
    assert r[2]['status']=='identity-degenerate' and bool((wk[2]==1).all())
    assert float(wk[0].max())==pytest.approx(20.)
    assert all(s['residual']<=1e-5 for s in r)
    rho=torch.tensor([[.1,.99]],dtype=torch.float64)
    gamma=gamma_from_rho(rho)
    assert float(gamma[0,1])>float(gamma[0,0])
    f=solve(torch.tensor([[[1.,3.],[2.,4.]]]),torch.ones(1,2)*gamma,torch.ones(1,2))
    n=solve(torch.tensor([[[1.,3.],[2.,4.]]]),torch.ones(1,2),torch.ones(1,2))
    assert f[2][0]['success'] and n[2][0]['success']
    assert not torch.allclose(f[0],n[0])
    assert gamma_from_rho(torch.tensor([0.,1.])).isfinite().all()
    assert solve(E[:1],B[:1],M[:1],max_iterations=0)[2][0]['success'] is False
