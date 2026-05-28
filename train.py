from src.knn import KNN
from src.metric import accuracy
from src.data_loader import load_cifar10_
import numpy as np

x_train,y_train,x_test,y_test=load_cifar10_()
x_train=x_train[:5000]
y_train=y_train[:5000]
x_test=x_test[:500]
y_test=y_test[:500]
x_train=x_train.reshape(x_train.shape[0],-1)
x_test=x_test.reshape(x_test.shape[0],-1)
y_train=y_train.flatten()
y_test=y_test.flatten()

model=KNN(k=5)
model.train(x_train,y_train)
ypred=model.predict_withloop(x_test,0)
print("accuracy:",accuracy(y_test,ypred))
time = model.compute_time(x_test,0)
print(time)
