"""Offline checks for the faithful TensorFlow model and preprocessing ports."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

TF_AVAILABLE=importlib.util.find_spec('tensorflow') is not None
if TF_AVAILABLE:
    import numpy as np
    import tensorflow as tf
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
    from tensorflow_models import vgg19,efficientnet_b0
    from tensorflow_train import preprocess,affine_mnist,make_datasets,train_experiment


@unittest.skipUnless(TF_AVAILABLE,'TensorFlow extra not installed')
class TensorFlowTrainingTests(unittest.TestCase):
    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_reference_model_architectures(self):
        vgg=vgg19()
        self.assertEqual(sum(isinstance(layer,tf.keras.layers.Conv2D) for layer in vgg.layers),16)
        self.assertEqual(sum(isinstance(layer,tf.keras.layers.MaxPooling2D) for layer in vgg.layers),5)
        self.assertEqual(tuple(vgg(tf.zeros((2,32,32,3)),training=False).shape),(2,10))
        self.assertEqual(vgg.get_layer('bn_0').epsilon,1e-5)
        self.assertEqual(vgg.get_layer('bn_0').momentum,.9)
        tf.keras.backend.clear_session()
        efficient=efficientnet_b0()
        self.assertEqual(sum(isinstance(layer,tf.keras.layers.DepthwiseConv2D) for layer in efficient.layers),16)
        self.assertEqual(efficient.get_layer('classifier_dropout').rate,.2)
        self.assertEqual(efficient.get_layer('block_1_depthwise').padding,'valid')
        self.assertEqual(tuple(efficient(tf.zeros((2,32,32,3)),training=False).shape),(2,10))

    def test_affine_identity_and_translation(self):
        image=tf.cast(tf.reshape(tf.range(32*32*3)%256,(32,32,3)),tf.uint8)
        actual=affine_mnist(image,tf.constant(0.),tf.constant(0.),tf.constant(0.))
        np.testing.assert_array_equal(actual.numpy(),image.numpy())
        pixel=np.zeros((32,32,3),np.uint8);pixel[16,16]=255
        shifted=affine_mnist(tf.constant(pixel),tf.constant(0.),tf.constant(2.),tf.constant(0.)).numpy()
        np.testing.assert_array_equal(shifted[16,18],[255]*3)
        np.testing.assert_array_equal(shifted[16,16],[0]*3)

    def test_preprocessing_shapes_and_normalization(self):
        for training in [False,True]:
            image,label=preprocess(tf.ones((28,28,1),tf.uint8)*255,tf.constant(3),'mnist',training)
            self.assertEqual(tuple(image.shape),(32,32,3));self.assertEqual(int(label.numpy()),3)
            tf.debugging.assert_all_finite(image,'MNIST pixels')
        image,_=preprocess(tf.ones((28,28,1),tf.uint8)*255,0,'mnist',False)
        np.testing.assert_allclose(image.numpy(),(1.-.1307)/.3081,rtol=1e-6)
        image,_=preprocess(tf.ones((32,32,3),tf.uint8)*255,0,'cifar10',False)
        np.testing.assert_allclose(image.numpy()[0,0],(1.-np.array([.4914,.4822,.4465]))/np.array([.2023,.1994,.2010]),rtol=1e-6)

    def test_data_pipeline_batches(self):
        for dataset,shape in [('mnist',(28,28,1)),('cifar10',(32,32,3))]:
            arrays=((np.zeros((8,*shape),np.uint8),np.arange(8,dtype=np.int64)),)*2
            training,testing=make_datasets(dataset,arrays,batch_size=4,workers=1)
            for data in [training,testing]:
                images,labels=next(iter(data))
                self.assertEqual(tuple(images.shape),(4,32,32,3));self.assertEqual(tuple(labels.shape),(4,))
                self.assertEqual(images.dtype,tf.float32);self.assertEqual(labels.dtype,tf.int64)

    def test_seeded_parallel_augmentation_is_reproducible(self):
        rng=np.random.default_rng(42)
        for dataset,shape in [('mnist',(28,28,1)),('cifar10',(32,32,3))]:
            arrays=((rng.integers(0,256,(8,*shape),dtype=np.uint8),np.arange(8,dtype=np.int64)),)*2
            a,_=make_datasets(dataset,arrays,batch_size=4,seed=42,workers=2)
            b,_=make_datasets(dataset,arrays,batch_size=4,seed=42,workers=2)
            for batch_a,batch_b in zip(a,b):
                for x,y in zip(batch_a,batch_b):np.testing.assert_array_equal(x.numpy(),y.numpy())

    def test_reference_training_and_model_reload(self):
        # Actual experiment models, not a substitute network; no data downloads.
        for dataset,optimizer in [('cifar10','sgd'),('mnist','adam')]:
            with self.subTest(dataset=dataset,optimizer=optimizer),tempfile.TemporaryDirectory() as folder:
                model,history,output=train_experiment(dataset=dataset,optimizer_name=optimizer,epochs=1,
                    batch_size=16,window_size=1,fake_data=True,workers=1,output_dir=Path(folder)/'run')
                self.assertEqual(len(history),1);self.assertEqual(int(model.optimizer.step_count.numpy()),2)
                for key,value in history[0].items():self.assertTrue(np.isfinite(value),key)
                restored=tf.keras.models.load_model(output/'last.keras')
                self.assertIs(type(restored.optimizer),type(model.optimizer))
                np.testing.assert_array_equal(model(tf.zeros((1,32,32,3)),training=False).numpy(),
                                              restored(tf.zeros((1,32,32,3)),training=False).numpy())
                for a,b in zip(model.optimizer.variables,restored.optimizer.variables):
                    np.testing.assert_array_equal(a.numpy(),b.numpy())
                tf.keras.backend.clear_session()


if __name__=='__main__':unittest.main(verbosity=2)
