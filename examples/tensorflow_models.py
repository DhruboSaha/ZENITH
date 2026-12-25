"""TensorFlow ports of the supplied VGG19 and CIFAR-style EfficientNetB0.

These are the experiment architectures, not keras.applications replacements.
Spatial padding and BN retention/epsilon match the supplied model definitions.
Keras BN running-variance updates and framework RNGs still differ from PyTorch.
"""
import math
import tensorflow as tf

L = tf.keras.layers


def conv(x, in_channels, out_channels, kernel=1, stride=1, bias=False, name='conv'):
    bound = 1. / math.sqrt(in_channels * kernel * kernel)
    if kernel > 1:
        x = L.ZeroPadding2D(kernel // 2, name=name+'_pad')(x)
    return L.Conv2D(out_channels, kernel, strides=stride, padding='valid', use_bias=bias,
                    kernel_initializer=tf.keras.initializers.RandomUniform(-bound,bound),
                    bias_initializer=tf.keras.initializers.RandomUniform(-bound,bound),name=name)(x)


def bn(x, name):
    return L.BatchNormalization(momentum=.9,epsilon=1e-5,name=name)(x)


def dense(x, in_features, name='classifier'):
    bound=1./math.sqrt(in_features)
    return L.Dense(10,kernel_initializer=tf.keras.initializers.RandomUniform(-bound,bound),
                   bias_initializer=tf.keras.initializers.RandomUniform(-bound,bound),name=name)(x)


def vgg19():
    inputs=tf.keras.Input((32,32,3));x=inputs;incoming=3;index=0;pool=0
    for value in [64,64,'M',128,128,'M',256,256,256,256,'M',512,512,512,512,'M',512,512,512,512,'M']:
        if value=='M':
            x=L.MaxPooling2D(2,strides=2,padding='valid',name=f'pool_{pool}')(x);pool+=1
        else:
            x=conv(x,incoming,value,3,bias=True,name=f'conv_{index}')
            x=L.ReLU(name=f'relu_{index}')(bn(x,f'bn_{index}'));incoming=value;index+=1
    x=L.Flatten(name='flatten')(x)
    return tf.keras.Model(inputs,dense(x,512),name='reference_vgg19')


def efficientnet_b0():
    inputs=tf.keras.Input((32,32,3))
    x=L.Activation('swish')(bn(conv(inputs,3,32,3,name='stem_conv'),'stem_bn'))
    incoming=32;index=0
    for count,expand,outgoing,kernel,stride in zip([1,2,2,3,3,4,1],[1,6,6,6,6,6,6],
            [16,24,40,80,112,192,320],[3,3,5,3,5,5,3],[1,2,2,2,1,2,1]):
        for step_stride in [stride]+[1]*(count-1):
            prefix=f'block_{index}';residual=x;channels=expand*incoming
            if expand!=1:
                x=L.Activation('swish')(bn(conv(x,incoming,channels,name=prefix+'_expand_conv'),prefix+'_expand_bn'))
            x=L.ZeroPadding2D(kernel//2,name=prefix+'_depthwise_pad')(x)
            bound=1./math.sqrt(kernel*kernel)
            x=L.DepthwiseConv2D(kernel,strides=step_stride,padding='valid',use_bias=False,
                depthwise_initializer=tf.keras.initializers.RandomUniform(-bound,bound),name=prefix+'_depthwise')(x)
            x=L.Activation('swish')(bn(x,prefix+'_depthwise_bn'))
            se=L.GlobalAveragePooling2D(keepdims=True,name=prefix+'_se_pool')(x)
            se_channels=int(incoming*.25)
            se=L.Activation('swish')(conv(se,channels,se_channels,bias=True,name=prefix+'_se_reduce'))
            se=L.Activation('sigmoid')(conv(se,se_channels,channels,bias=True,name=prefix+'_se_expand'))
            x=L.Multiply()([x,se])
            x=bn(conv(x,channels,outgoing,name=prefix+'_project_conv'),prefix+'_project_bn')
            if step_stride==1 and incoming==outgoing:
                # Block drop-connect is disabled in the supplied model's effective graph.
                x=L.Add(name=prefix+'_add')([residual,x])
            incoming=outgoing;index+=1
    x=L.GlobalAveragePooling2D()(x)
    x=L.Dropout(.2,name='classifier_dropout')(x)
    return tf.keras.Model(inputs,dense(x,320),name='reference_efficientnet_b0')
