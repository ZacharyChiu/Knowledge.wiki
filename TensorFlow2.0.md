# 用TensorFlow2.0构建模型
## 线性回归模型搭建
![](https://img.shields.io/badge/使用的模块-tensorFlow-green.svg) 
![](https://img.shields.io/badge/-pandas-green.svg) 
![](https://img.shields.io/badge/-matplotlib-green.svg)  
![](https://img.shields.io/badge/用到的资源-csv格式列表文件-blue.svg) 
### 线性回归
这里使用的例子：**受教育年数**和**工作收入**之间的关系。  
假设**受教育年数**与**收入**之间为线性关系。则可以得出简单的一次线性方程：`f(x)=ax+b`  
**目标**：求出`a`和`b`  
**解决方案**：用已有的的数据集中大量`f(x)`和`x`来猜测`a`和`b`的值，并用**损失函数**来判断猜测的结果与真实数据之间的差距，设法使**差距**不断缩小。  
* **损失函数** --> 这里使用`均方差`  
> (f(x)-y)^2/n
### 代码
* 导入必要模块  
```python
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
```
  
```python
print('TensorFlow Version:{}'.format(tf.__version__))  # 以格式化方式打印TensorFlow版本号
data = pd.read_csv('data\\test.csv')  # 读取数据集
x = data.x  # type: <class 'pandas.core.series.Series'>
y = data.y
```
* 这里使用顺序模型: Sequential  
```python
model = tf.keras.Sequential()  # 初始化一个模型
```
* 配置模型
```python
model.add(
	tf.keras.layers.Dense(1,input_shape=(1,))  # 参数说明：Dense(输出数据的维度, input_shape(输入数据维度元组形式))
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