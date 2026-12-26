import unittest
import numpy as np
from memory import SLOT,History
from recap import advantage,labels,condition

class Tests(unittest.TestCase):
    def test_n_step(self):
        np.testing.assert_allclose(advantage([0,0,1],[.2,.4,.6],2,.5),[-.05,.1,.4])
    def test_terminal(self):
        np.testing.assert_allclose(advantage([0,1],[0,0]),[.99,1])
    def test_warmup(self):
        self.assertEqual(labels([dict(intervention=[1,0])],warmup=True),[["positive","none"]])
    def test_critic(self):
        eps=[dict(intervention=[1,0,0],features=[[i],[i+1],[i+2]],success=i%2) for i in range(6)]
        result=labels(eps,n=2)
        self.assertTrue(all(r[0]=="positive" for r in result))
        self.assertIn("negative",sum(result,[]))
    def test_missing_outcome(self):
        with self.assertRaises(ValueError):
            labels([dict(intervention=[0],features=[[0]],success=1)]*4)
    def test_dropout(self):
        self.assertEqual(condition("test","negative",1,np.random.default_rng(0)),"test")
    def test_reset(self):
        h=History(1)
        x=dict(image={"base_0_rgb":np.zeros((2,2,3))},image_mask={SLOT:False})
        self.assertIs(h.push(0,0,x),x)
        self.assertTrue(h.push(0,1,x)["image_mask"][SLOT])
        self.assertIs(h.push(0,3,x),x)
        self.assertIs(h.push(1,0,x),x)
if __name__=="__main__":
    unittest.main()
