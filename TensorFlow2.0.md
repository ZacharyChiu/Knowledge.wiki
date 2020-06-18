# 资料
[简单粗暴TF2.0教程|TensorFlow官方教程](https://tf.wiki/zh_hans/preface.html)  
[TensorFlow2教程|知乎](https://zhuanlan.zhihu.com/p/59507137)
***
# 用TensorFlow2.0构建神经网络模型
## 线性回归模型搭建
![](https://img.shields.io/badge/使用的模块-tensorFlow-green.svg) 
![](https://img.shields.io/badge/-pandas-green.svg) 
![](https://img.shields.io/badge/-numpy-green.svg) 
![](https://img.shields.io/badge/-matplotlib-green.svg)  
![](https://img.shields.io/badge/用到的资源-csv格式列表文件-blue.svg) 
### 实例
> 这里我随便写了一段代码,生成一个数据集，包含一个自变量`x`和因变量`y`。  
代码如下：
  
```python
import random
print('序号,x,y')
for i in range(50):
	row = str(i+1)+','+str(random.randint(0,99))+','+str(random.randint(0,99))
	print(row)
```
  
**目标**：现在要找出`x`和`y`的关系，设`f(x) = ax+b`，那么，我们现在只需要求出`a`和`b`，就得到`x`和`y`的关系了。  
**解决方案**：用已有的的数据集中大量`f(x)`和`x`来猜测`a`和`b`的值，并用**损失函数**来判断猜测的结果与真实数据之间的差距，设法使**差距**不断缩小。  
* **损失函数** --> 这里使用`均方差`  
> (f(x)-y)^2/n
### 代码
* 导入必要模块  
```python
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
```
  
```python
print('TensorFlow Version:{}'.format(tf.__version__))  # 以格式化方式打印TensorFlow版本号
data = pd.read_csv('data\\test.csv')  # 读取数据集
plt.scatter(data.x,data.y)  # 绘制点状图
plt.show() 
x = data.x  # type: <class 'pandas.core.series.Series'>
y = data.y
```
**点状图**  
![](https://hbimg.huabanimg.com/637f7de9d331633b69cc5a450df47df264f61a9f338e-aXGqLu)  
* 这里使用顺序模型: Sequential  
```python
model = tf.keras.Sequential()  # 初始化一个模型
```
* 配置模型
```python
model.add(
	tf.keras.layers.Dense(1,input_shape=(1,))  
	)
```
> * 使用`add`给模型添加层
> * Dense是一种常见的层，相当于添加一个`ax+b`
> * Dense的参数说明  
Dense(输出数据的维度, input_shape(输入数据维度元组形式))  
代码中的`input_shape=(1,)`之所以是`(1,)`而不是`1`，就是因为该参数是**元素**
```python
model.summary()   # 显示模型信息
```
**运行结果**  
```
TensorFlow Version:2.0.0
2020-06-17 21:35:20.975832: I tensorflow/core/platform/cpu_feature_guard.cc:142] Your CPU supports instructions that this TensorFlow binary was not compiled to use: AVX2
Model: "sequential"
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
dense (Dense)                (None, 1)                 2
=================================================================
Total params: 2
Trainable params: 2
Non-trainable params: 0
_________________________________________________________________
```
> `Output Shape`下方`(None, 1)`中的`None`代表神经网络的第一个维度 -- **样本**  
在搭建模型的时候，不用去管它。  
`Param`代表参数，这里有2个，相当于上面说的`ax+b`中的`a`和`b`。  
  
* 配置算法
```python
model.compile( optimizer='adam',  # 优化方法：梯度下降，默认学习速率为0.001
	loss='mse'  # 损失函数：均方差
	)
```
  
* 用fit方法训练,并记录下来（history）
```python
history = model.fit(x,y,epochs=5000)  #对所有数据的训练次数：5000次
```
**运行结果**
```
.
.
.
Epoch 502/5000
50/50 [==============================] - 0s 200us/sample - loss: 12823.7600
Epoch 503/5000
50/50 [==============================] - 0s 100us/sample - loss: 12800.8573
Epoch 504/5000
50/50 [==============================] - 0s 100us/sample - loss: 12776.5228

.
.
.
Epoch 4997/5000
50/50 [==============================] - 0s 80us/sample - loss: 10.0361
Epoch 4998/5000
50/50 [==============================] - 0s 60us/sample - loss: 10.0358
Epoch 4999/5000
50/50 [==============================] - 0s 120us/sample - loss: 10.0359
Epoch 5000/5000
50/50 [==============================] - 0s 80us/sample - loss: 10.0373
<tensorflow.python.keras.callbacks.History object at 0x000001ADA773AB08>
```
* 测试训练后的模型
```python
print(model.predict(np.array([50])))
```
> 填入参数的数据类型为numpy。  
如果要把先前的数据集作为测试集，则需要进行格式转换，因为先前数据是`pandas`的`Series`类。否则会报错：  
```
WARNING:tensorflow:Falling back from v2 loop because of error: Failed to find data adapter that can handle input: <class 'pandas.core.series.Series'>, <class 'NoneType'>
```
转换方法如下：  
```python
x_test = x.to_numpy()
print(model.predict(x_test))
```
***
