import numpy as np
import time

class KNN:
    def __init__(self,k=3):
        self.k=k

    def train(self,x,y):
        self.xtr=x
        self.ytr=y

    def compute_l1_distance(self,x):
        return np.sum(np.abs(self.xtr-x),axis =1)

    def compute_l2_distance(self,x):
        return np.sqrt(np.sum((self.xtr-x)**2,axis=1))

    def compute_twoloop_distance(self,x):
        dist=np.zeros((x.shape[0],self.xtr.shape[0]))
        for i in range(x.shape[0]):
            for j in range(self.xtr.shape[0]):
                dist[i,j]=np.sqrt(np.sum((self.xtr[j]-x[i])**2))
        return dist

    def compute_oneloop_distance(self,x):
        dist=np.zeros((x.shape[0],self.xtr.shape[0]))
        for i in range(x.shape[0]):
            dist[i]=self.compute_l2_distance(x[i])
        return dist

    def compute_noloop_distance(self,x):
        x_square = np.sum(x**2, axis =1,keepdims=True)
        xtr_square=np.sum(self.xtr**2,axis=1,keepdims=True)
        cross_term=np.dot(x,self.xtr.T)
        dist = np.sqrt(x_square + xtr_square.T - 2*cross_term)
        return dist

    def predict_withloop(self,x,num_loops:int):
        if num_loops==0:
            distances=self.compute_noloop_distance(x)
        elif num_loops==1:
            distances=self.compute_oneloop_distance(x)
        elif num_loops==2:
            distances=self.compute_twoloop_distance(x)
        else:
            raise ValueError("num_loops should be 0,1 or 2")
        return self.predict(x,distances)

    def predict(self,x_tests,distances):
        y_pred=np.zeros(x_tests.shape[0],dtype=int)
        num_test=x_tests.shape[0]
        for i in range(num_test):
            knn_idx = np.argsort(distances[i])[:self.k]
            knn_labels=self.ytr[knn_idx]
            y_pred[i]=np.bincount(knn_labels).argmax()
        return y_pred

    def compute_time(self,x,num_loops):
        start_time=time.time()
        self.predict_withloop(x,num_loops)
        end_time=time.time()
        return f"Time taken: {end_time-start_time} seconds"



