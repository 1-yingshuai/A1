from math import cos, pi



class CosineDecay_for_loss():
    def __init__(self,
                 init_decay_epochs,
                 T):
        self.T=T
        self.init_decay_epochs = init_decay_epochs
        self.now_decay_rate = 0
        self.decay_iter_num = 1
        

    def step(self,epoch,loss):
        if epoch > self.init_decay_epochs and self.init_decay_epochs+self.T>epoch:
             self.now_decay_rate = ((1 + cos(pi * epoch / self.T)) / 2)
             loss = loss * self.now_decay_rate
        elif epoch <self.init_decay_epochs:
             return loss
        else :
             loss=loss*self.now_decay_rate

        return loss

    def get_decay_rate(self):
        return self.now_decay_rate