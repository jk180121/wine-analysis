import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv('data/wine.csv').to_numpy()
X=df[:,9]   #説明変数sulphates
Y=df[:,11]   #目的変数quality

#平均
x_mean=np.mean(X)
y_mean=np.mean(Y)

#回帰係数
a=np.sum((X-x_mean)*(Y-y_mean))/np.sum((X-x_mean)**2)

#切片
b=y_mean-a*x_mean

#回帰直線
y_pred=a*X+b

#グラフ描画
plt.scatter(X,Y,color='blue',label='Data')
plt.plot(X,y_pred,color='red',label="Regression Line")
plt.xlabel("sulphates")
plt.ylabel("quality")
plt.legend()
plt.show()
