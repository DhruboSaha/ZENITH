"""TensorFlow ports of the original MNIST and CIFAR-10 training setups."""
import argparse
import csv
from datetime import datetime
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import time

import numpy as np
import tensorflow as tf

from zenith.tensorflow import ZENITH_SGD, ZENITH_Adam, ZENITH_AdamW
from tensorflow_models import vgg19, efficientnet_b0

OPTIMIZERS={'sgd':ZENITH_SGD,'adam':ZENITH_Adam,'adamw':ZENITH_AdamW}


def load_arrays(dataset, data_root=None):
    """Use the official Keras data loader or an existing verified torchvision cache."""
    if data_root is None:
        loader=tf.keras.datasets.mnist if dataset=='mnist' else tf.keras.datasets.cifar10
        (x,y),(xt,yt)=loader.load_data()
    elif dataset=='mnist':
        folder=Path(data_root)/'MNIST/raw'
        def read(name, offset):
            path=folder/name
            if path.exists():
                payload=path.read_bytes()
            else:
                with gzip.open(str(path)+'.gz','rb') as f:payload=f.read()
            return np.frombuffer(payload,np.uint8,offset=offset)
        x=read('train-images-idx3-ubyte',16).reshape(-1,28,28)
        y=read('train-labels-idx1-ubyte',8)
        xt=read('t10k-images-idx3-ubyte',16).reshape(-1,28,28)
        yt=read('t10k-labels-idx1-ubyte',8)
    else:
        folder=Path(data_root)/'cifar-10-batches-py'
        def read(name):
            # Standard official CIFAR Python batches, from the user's trusted cache.
            with (folder/name).open('rb') as f:batch=pickle.load(f,encoding='latin1')
            return batch['data'].reshape(-1,3,32,32).transpose(0,2,3,1),np.asarray(batch['labels'])
        batches=[read(f'data_batch_{i}') for i in range(1,6)]
        x=np.concatenate([a for a,b in batches]);y=np.concatenate([b for a,b in batches]);xt,yt=read('test_batch')
    if dataset=='mnist':x=x[...,None];xt=xt[...,None]
    return (x,np.asarray(y).reshape(-1).astype('int64')),(xt,np.asarray(yt).reshape(-1).astype('int64'))


def affine_mnist(image, angle, tx, ty):
    """Inverse nearest-neighbor affine transform with black fill, like the reference."""
    cosine=tf.cos(angle);sine=tf.sin(angle);center=tf.constant(15.5,tf.float32)
    transform=tf.stack([cosine,sine,center-cosine*(center+tx)-sine*(center+ty),
                        -sine,cosine,center+sine*(center+tx)-cosine*(center+ty),0.,0.])
    return tf.raw_ops.ImageProjectiveTransformV3(images=image[None],transforms=transform[None],
        output_shape=tf.constant([32,32]),interpolation='NEAREST',fill_mode='CONSTANT',fill_value=0.)[0]


def preprocess(image, label, dataset, training, seed=None):
    seeds=tf.random.experimental.stateless_split(seed,3) if seed is not None else None
    if dataset=='mnist':
        # The source resizes uint8 PIL images before ToTensor; retain quantization.
        image=tf.cast(tf.clip_by_value(tf.round(tf.image.resize(image,[32,32],method='bilinear',antialias=True)),0,255),tf.uint8)
        image=tf.image.grayscale_to_rgb(image)
        if training:
            def uniform(low,high,index):
                return tf.random.uniform([],low,high) if seeds is None else tf.random.stateless_uniform([],seeds[index],low,high)
            angle=uniform(-5.,5.,0)*(np.pi/180.)
            tx=tf.round(uniform(-3.2,3.2,1));ty=tf.round(uniform(-3.2,3.2,2))
            image=affine_mnist(image,angle,tx,ty)
        image=(tf.cast(image,tf.float32)/255.-.1307)/.3081
    else:
        if training:
            image=tf.pad(image,[[4,4],[4,4],[0,0]],mode='REFLECT')
            image=(tf.image.random_crop(image,[32,32,3]) if seeds is None else
                   tf.image.stateless_random_crop(image,[32,32,3],seeds[0]))
            image=(tf.image.random_flip_left_right(image) if seeds is None else
                   tf.image.stateless_random_flip_left_right(image,seeds[1]))
        image=(tf.cast(image,tf.float32)/255.-tf.constant([.4914,.4822,.4465]))/tf.constant([.2023,.1994,.2010])
    return tf.ensure_shape(image,(32,32,3)),tf.cast(label,tf.int64)


def make_datasets(dataset, arrays, batch_size=128, seed=42, workers=6):
    def create(values, training):
        x,y=values
        data=tf.data.Dataset.from_tensor_slices((x,y))
        if training:
            data=data.shuffle(len(y),seed=seed,reshuffle_each_iteration=True)
            random_seeds=tf.data.Dataset.random(seed=seed,rerandomize_each_iteration=True)
            data=tf.data.Dataset.zip((data,random_seeds))
            data=data.map(lambda pair,value:preprocess(pair[0],pair[1],dataset,True,
                tf.stack([tf.cast(seed,tf.int32),tf.cast(value,tf.int32)])),num_parallel_calls=workers,deterministic=True)
        else:
            data=data.map(lambda image,label:preprocess(image,label,dataset,False),num_parallel_calls=workers,deterministic=True)
        options=tf.data.Options();options.threading.private_threadpool_size=workers
        options.threading.max_intra_op_parallelism=1
        return data.batch(batch_size).with_options(options).prefetch(2)
    return create(arrays[0],True),create(arrays[1],False)


def train_experiment(dataset='mnist',optimizer_name='sgd',epochs=None,batch_size=128,
        window_size=5000,data_root=None,output_dir=None,train_limit=None,test_limit=None,
        fake_data=False,workers=6,seed=None,checkpoint_every=1):
    """Train the reference model, saving epoch/batch metrics and complete .keras state."""
    if dataset not in ['mnist','cifar10'] or optimizer_name not in OPTIMIZERS:raise ValueError('Unknown dataset/optimizer')
    epochs=epochs if epochs is not None else (50 if dataset=='mnist' else 150)
    if epochs<1 or batch_size<1 or workers<1 or checkpoint_every<1:raise ValueError('Training counts must be positive')
    seed=seed if seed is not None else (42 if dataset=='mnist' else 44)
    tf.keras.utils.set_random_seed(seed)
    if fake_data:
        rng=np.random.default_rng(seed);shape=(28,28,1) if dataset=='mnist' else (32,32,3)
        arrays=tuple((rng.integers(0,256,(count,*shape),dtype=np.uint8),rng.integers(0,10,count,dtype=np.int64)) for count in [32,16])
    else:arrays=load_arrays(dataset,data_root)
    arrays=tuple((x[:limit],y[:limit]) if limit is not None else (x,y) for (x,y),limit in zip(arrays,[train_limit,test_limit]))
    if any(len(y)==0 for x,y in arrays):raise ValueError('Empty dataset')
    training,testing=make_datasets(dataset,arrays,batch_size,seed,workers)
    model=efficientnet_b0() if dataset=='mnist' else vgg19()
    options=dict(window_size=window_size)
    if optimizer_name!='sgd':options['epsilon']=1e-8  # Match the previous experiment's configured value.
    if optimizer_name=='adamw':options['weight_decay']=.01
    optimizer=OPTIMIZERS[optimizer_name](**options)
    loss_fn=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer,loss=loss_fn,jit_compile=False)
    optimizer.build(model.trainable_variables)
    loss_mean=tf.keras.metrics.Mean();train_acc=tf.keras.metrics.SparseCategoricalAccuracy()
    norm_mean=tf.keras.metrics.Mean(dtype='float64')
    test_loss=tf.keras.metrics.Mean();test_acc=tf.keras.metrics.SparseCategoricalAccuracy()
    signature=[tf.TensorSpec([None,32,32,3],tf.float32),tf.TensorSpec([None],tf.int64)]
    @tf.function(input_signature=signature)
    def train_step(images,labels):
        with tf.GradientTape() as tape:
            logits=model(images,training=True);loss=loss_fn(labels,logits)
        optimizer.apply_gradients(zip(tape.gradient(loss,model.trainable_variables),model.trainable_variables))
        loss_mean.update_state(loss,sample_weight=tf.cast(tf.shape(labels)[0],tf.float32))
        train_acc.update_state(labels,logits);norm_mean.update_state(optimizer.last_grad_norm)
        return loss,tf.identity(optimizer.last_grad_norm),tf.identity(optimizer.learning_rate)
    @tf.function(input_signature=signature)
    def test_step(images,labels):
        logits=model(images,training=False)
        test_loss.update_state(loss_fn(labels,logits),sample_weight=tf.cast(tf.shape(labels)[0],tf.float32))
        test_acc.update_state(labels,logits)
    output=Path(output_dir or Path('runs')/('tensorflow_'+dataset+'_'+optimizer_name+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    output.mkdir(parents=True,exist_ok=False)
    config=dict(framework='tensorflow',tensorflow=tf.__version__,keras=version('keras'),dataset=dataset,
        model=model.name,optimizer=type(optimizer).__name__,optimizer_config=optimizer.get_config(),
        epochs=epochs,batch_size=batch_size,window_size=window_size,seed=seed,workers=workers,
        train_examples=len(arrays[0][1]),test_examples=len(arrays[1][1]),fake_data=fake_data,
        train_limit=train_limit,test_limit=test_limit,data_root=str(data_root) if data_root else None)
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    fields=['Epoch','Train Loss','Train Accuracy (%)','Validation Loss','Validation Accuracy (%)','L2 Norm','Time Elapsed (s)','LR']
    history=[];started=time.time()
    print(f'{dataset}: {model.name}, {type(optimizer).__name__}, {config["train_examples"]} train / {config["test_examples"]} test, output={output}',flush=True)
    with (output/'epochs.csv').open('w',newline='') as epoch_file,(output/'batches.csv').open('w',newline='') as batch_file:
        epoch_writer=csv.DictWriter(epoch_file,fieldnames=fields);epoch_writer.writeheader()
        batch_writer=csv.DictWriter(batch_file,fieldnames=['Epoch','Batch','Batch Loss','L2 Norm','LR']);batch_writer.writeheader()
        for epoch in range(1,epochs+1):
            for metric in [loss_mean,train_acc,norm_mean,test_loss,test_acc]:metric.reset_state()
            for index,(images,labels) in enumerate(training,1):
                loss,norm,rate=train_step(images,labels)
                batch_writer.writerow({'Epoch':epoch,'Batch':index,'Batch Loss':float(loss.numpy()),'L2 Norm':float(norm.numpy()),'LR':float(rate.numpy())})
            for images,labels in testing:test_step(images,labels)
            row=dict(zip(fields,[epoch,float(loss_mean.result().numpy()),100.*float(train_acc.result().numpy()),
                float(test_loss.result().numpy()),100.*float(test_acc.result().numpy()),float(norm_mean.result().numpy()),
                time.time()-started,float(optimizer.learning_rate.numpy())]))
            history.append(row);epoch_writer.writerow(row);epoch_file.flush();batch_file.flush()
            print(f'Epoch {epoch}/{epochs} | Train {row["Train Loss"]:.6f} / {row["Train Accuracy (%)"]:.2f}% | '
                f'Test {row["Validation Loss"]:.6f} / {row["Validation Accuracy (%)"]:.2f}% | LR {row["LR"]:.7g}',flush=True)
            if epoch%checkpoint_every==0 or epoch==epochs:
                temporary=output/'last.tmp.keras';model.save(temporary);temporary.replace(output/'last.keras')
                (output/'last.json').write_text(json.dumps({'completed_epoch':epoch,'optimizer_steps':int(optimizer.step_count.numpy())})+'\n')
    return model,history,output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['mnist','cifar10'],default='mnist')
    parser.add_argument('--optimizer',dest='optimizer_name',choices=list(OPTIMIZERS),default='sgd')
    parser.add_argument('--epochs',type=int);parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--window-size',type=int,default=5000);parser.add_argument('--data-root',type=Path)
    parser.add_argument('--output-dir',type=Path);parser.add_argument('--train-limit',type=int)
    parser.add_argument('--test-limit',type=int);parser.add_argument('--fake-data',action='store_true')
    parser.add_argument('--workers',type=int,default=6);parser.add_argument('--seed',type=int)
    parser.add_argument('--checkpoint-every',type=int,default=1)
    train_experiment(**vars(parser.parse_args()))


if __name__=='__main__':main()
