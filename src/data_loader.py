from tensorflow.keras.datasets import cifar10
import numpy as np

def load_cifar10_():
    cifar=cifar10.load_data()
    (x_train,y_train),(x_test,y_test)=cifar
    x_train=x_train/255
    x_test=x_test/255
    return x_train, y_train, x_test, y_test


