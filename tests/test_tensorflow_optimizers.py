"""TensorFlow-native reference comparisons; no PyTorch dependency."""
from collections import deque
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
import warnings

TF_AVAILABLE = importlib.util.find_spec('tensorflow') is not None
if TF_AVAILABLE:
    import numpy as np
    import tensorflow as tf
    from zenith.tensorflow import ZENITH_SGD, ZENITH_Adam, ZENITH_AdamW
    VARIANTS = [(ZENITH_SGD, tf.keras.optimizers.SGD, .1),
                (ZENITH_Adam, tf.keras.optimizers.Adam, .001),
                (ZENITH_AdamW, tf.keras.optimizers.AdamW, .001)]
else:
    VARIANTS = []


class PythonSchedule:
    """Independent deque/float controller, matching the original notebook."""
    def __init__(self, initial_lr, window_size):
        self.initial = initial_lr
        self.window = deque(maxlen=window_size)
        self.total = 0.
        self.peak = 0.
        self.size = window_size

    def update(self, norm):
        if len(self.window) == self.size:
            self.total -= self.window[0]
        self.window.append(float(norm)); self.total += float(norm)
        if len(self.window) < self.size:
            return self.initial
        mean = self.total / float(self.size)
        self.peak = max(self.peak, mean)
        return self.initial * (mean / self.peak) ** 1.0 if self.peak > 1e-8 else self.initial


@unittest.skipUnless(TF_AVAILABLE, 'TensorFlow extra not installed')
class TensorFlowOptimizerTests(unittest.TestCase):
    def compare_native(self, cls, native_cls, lr, compiled, dtype='float32', **options):
        initial = tf.constant([1., -2.], dtype=dtype)
        p, q = tf.Variable(initial), tf.Variable(initial)
        native = native_cls(learning_rate=lr, **options)
        opt = cls(learning_rate=lr, window_size=3, **options)
        native.build([p]); opt.build([q])
        schedule = PythonSchedule(lr, 3)
        def reference_step(gradient):
            native.apply_gradients([(gradient,p)])
            return tf.identity(p)
        def update(gradient):
            opt.apply_gradients([(gradient, q)])
            return tf.identity(q), tf.identity(opt.learning_rate), tf.identity(opt.last_grad_norm)
        if compiled:
            update = tf.function(update)
            reference_step = tf.function(reference_step)
        for i, value in enumerate([4., 3., 2., 1., .5, .2, .1, 2., 4., 8., .2, .1]):
            g = tf.constant([value, -value / 2], dtype=dtype)
            factor = options.get('loss_scale_factor')
            norm = float(tf.linalg.global_norm([g if factor is None else g / factor]).numpy())
            reference_step(g)
            native.learning_rate.assign(schedule.update(norm))
            actual, rate, measured = update(g)
            np.testing.assert_array_equal(actual.numpy(), p.numpy())
            np.testing.assert_array_equal(rate.numpy(), native.learning_rate.numpy())
            self.assertEqual(float(measured.numpy()), norm)
            self.assertEqual(float(opt.lr_window_sum.numpy()), schedule.total)
            self.assertEqual(float(opt.lr_max_so_far.numpy()), schedule.peak)
            self.assertEqual(int(opt.step_count.numpy()), i + 1)
            native_states = [v.numpy() for v in native.variables]
            actual_states = [v.numpy() for v in opt.variables if not v.name.startswith('zenith_')]
            self.assertEqual(len(native_states), len(actual_states))
            for a, b in zip(native_states, actual_states): np.testing.assert_array_equal(a, b)

    def test_native_reference_eager_and_tf_function(self):
        for cls, native, lr in VARIANTS:
            for compiled in [False, True]:
                for dtype in ['float32', 'float64']:
                    with self.subTest(optimizer=cls.__name__, compiled=compiled, dtype=dtype):
                        self.compare_native(cls, native, lr, compiled, dtype)

    def test_native_options(self):
        for compiled in [False, True]:
            for options in [dict(momentum=.9), dict(momentum=.9, nesterov=True),
                            dict(weight_decay=.01), dict(global_clipnorm=1.),
                            dict(clipnorm=.5), dict(clipvalue=.25),
                            dict(loss_scale_factor=8.), dict(use_ema=True, ema_overwrite_frequency=2)]:
                with self.subTest(compiled=compiled, options=options):
                    self.compare_native(ZENITH_SGD, tf.keras.optimizers.SGD, .1, compiled, **options)

    def test_adam_native_moments_and_options(self):
        for cls,native,lr in VARIANTS[1:]:
            for compiled in [False,True]:
                for options in [dict(amsgrad=True),dict(beta_1=.8,beta_2=.95,epsilon=1e-8),
                                dict(weight_decay=.01),dict(global_clipnorm=.5),dict(loss_scale_factor=8.)]:
                    with self.subTest(optimizer=cls.__name__,compiled=compiled,options=options):
                        self.compare_native(cls,native,lr,compiled,**options)

    def test_full_5000_step_window_in_graph(self):
        for cls, native_cls, lr in VARIANTS:
            with self.subTest(optimizer=cls.__name__):
                sequence = [1.] * 5000 + [.5] * 5
                controller = PythonSchedule(lr, 5000)
                next_rates = [controller.update(value) for value in sequence]
                used_rates = [lr] + next_rates[:-1]
                gradients = tf.constant(sequence, tf.float32)
                rates = tf.constant(used_rates, tf.float32)
                p, q = tf.Variable([1.]), tf.Variable([1.])
                native = native_cls(learning_rate=lr); native.build([p])
                opt = cls(learning_rate=lr); opt.build([q])
                @tf.function
                def run_reference():
                    for i in tf.range(len(sequence)):
                        native.learning_rate.assign(rates[i])
                        native.apply_gradients([(tf.reshape(gradients[i], (1,)), p)])
                    return tf.identity(p)
                @tf.function
                def run_zenith():
                    trace = tf.TensorArray(tf.float32, size=len(sequence))
                    for i in tf.range(len(sequence)):
                        opt.apply_gradients([(tf.reshape(gradients[i], (1,)), q)])
                        trace = trace.write(i, tf.identity(opt.learning_rate))
                    return tf.identity(q), trace.stack()
                expected = run_reference(); actual, trace = run_zenith()
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())
                np.testing.assert_array_equal(trace.numpy(), np.asarray(next_rates, np.float32))
                self.assertEqual(int(opt.step_count.numpy()), 5005)
                self.assertEqual(float(opt.lr_window_sum.numpy()), controller.total)
                self.assertEqual(float(opt.lr_max_so_far.numpy()), controller.peak)

    def test_window_one_uses_previous_lr(self):
        p=tf.Variable([0.]);opt=ZENITH_SGD(window_size=1)
        @tf.function
        def step(g):
            opt.apply_gradients([(g,p)])
            return tf.identity(p)
        for value in [2.,1.,1.]: step(tf.constant([value]))
        self.assertAlmostEqual(float(p.numpy()[0]), -.35, places=6)
        self.assertAlmostEqual(float(opt.learning_rate.numpy()), .05, places=7)

    def test_serialization_config_preserves_initial_rate(self):
        for cls, _, lr in VARIANTS:
            p=tf.Variable([1.]);opt=cls(window_size=1)
            for value in [4.,1.]:opt.apply_gradients([(tf.constant([value]),p)])
            self.assertLess(float(opt.learning_rate.numpy()), lr)
            self.assertEqual(opt.get_config()['learning_rate'], lr)
            restored=tf.keras.optimizers.deserialize(tf.keras.optimizers.serialize(opt))
            self.assertIsInstance(restored,cls)
            self.assertEqual(restored.window_size,1)
            self.assertEqual(int(restored.step_count.numpy()),0)
            self.assertAlmostEqual(float(restored.learning_rate.numpy()),lr,places=7)

    def test_tf_checkpoint_resume_before_at_after_window(self):
        for cls, _, lr in VARIANTS:
            for split in [2,3,7]:
                with self.subTest(optimizer=cls.__name__,split=split), tempfile.TemporaryDirectory() as folder:
                    p=tf.Variable([1.,-2.]);opt=cls(window_size=3);opt.build([p])
                    def step(variable,optimizer,i):
                        optimizer.apply_gradients([(tf.constant([1./(i+1),-.5/(i+1)]),variable)])
                    for i in range(split):step(p,opt,i)
                    path=tf.train.Checkpoint(parameter=p,optimizer=opt).save(str(Path(folder)/'state'))
                    q=tf.Variable([0.,0.]);restored=cls(window_size=3);restored.build([q])
                    tf.train.Checkpoint(parameter=q,optimizer=restored).restore(path).assert_consumed()
                    for i in range(split,12):
                        step(p,opt,i);step(q,restored,i)
                        np.testing.assert_array_equal(p.numpy(),q.numpy())
                        for a,b in zip(opt.variables,restored.variables):np.testing.assert_array_equal(a.numpy(),b.numpy())

    def make_model(self, optimizer):
        tf.keras.utils.set_random_seed(42)
        model=tf.keras.Sequential([tf.keras.Input(shape=(3,)),tf.keras.layers.Dense(5,activation='tanh'),tf.keras.layers.Dense(2)])
        model.compile(optimizer=optimizer,loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),jit_compile=False)
        return model

    def test_model_fit_graph_and_keras_save_resume(self):
        for cls, _, _ in VARIANTS:
            with self.subTest(optimizer=cls.__name__), tempfile.TemporaryDirectory() as folder:
                rng=np.random.default_rng(42);x=rng.normal(size=(64,3)).astype('float32');y=(x[:,0]>0).astype('int32')
                model=self.make_model(cls(window_size=3))
                options=tf.data.Options();options.threading.private_threadpool_size=1
                dataset=tf.data.Dataset.from_tensor_slices((x,y)).batch(8).with_options(options)
                history=model.fit(dataset,epochs=3,verbose=0)
                self.assertLess(history.history['loss'][-1],history.history['loss'][0])
                self.assertEqual(int(model.optimizer.step_count.numpy()),24)
                path=Path(folder)/'model.keras';model.save(path)
                restored=tf.keras.models.load_model(path)
                self.assertIsInstance(restored.optimizer,cls)
                np.testing.assert_array_equal(model(x,training=False).numpy(),restored(x,training=False).numpy())
                for a,b in zip(model.optimizer.variables,restored.optimizer.variables):np.testing.assert_array_equal(a.numpy(),b.numpy())
                model.train_on_batch(x[:8],y[:8]);restored.train_on_batch(x[:8],y[:8])
                for a,b in zip(model.weights,restored.weights):np.testing.assert_array_equal(a.numpy(),b.numpy())
                for a,b in zip(model.optimizer.variables,restored.optimizer.variables):np.testing.assert_array_equal(a.numpy(),b.numpy())

    def test_raw_norm_before_clipping_and_unscaling(self):
        for compiled in [False,True]:
            p=tf.Variable([0.,0.]);opt=ZENITH_SGD(window_size=1,global_clipnorm=1.,loss_scale_factor=8.)
            def step():opt.apply_gradients([(tf.constant([24.,32.]),p)])
            (tf.function(step) if compiled else step)()
            self.assertEqual(float(opt.last_grad_norm.numpy()),5.)
            np.testing.assert_allclose(p.numpy(),[-.06,-.08],rtol=1e-6)

    def test_mixed_precision_wrapper_skips_nonfinite_updates(self):
        p=tf.Variable([0.,0.]);inner=ZENITH_SGD(window_size=1)
        optimizer=tf.keras.mixed_precision.LossScaleOptimizer(inner,initial_scale=8.)
        optimizer.apply_gradients([(tf.constant([24.,32.]),p)])
        self.assertEqual(float(inner.last_grad_norm.numpy()),5.)
        self.assertEqual(int(inner.step_count.numpy()),1)
        before=p.numpy().copy()
        optimizer.apply_gradients([(tf.constant([float('inf'),0.]),p)])
        np.testing.assert_array_equal(p.numpy(),before)
        self.assertEqual(int(inner.step_count.numpy()),1)

    def test_zero_tiny_and_partial_none_gradients(self):
        for cls,_,lr in VARIANTS:
            for value in [0.,1e-10]:
                p=tf.Variable([1.]);opt=cls(window_size=2)
                for _ in range(4):opt.apply_gradients([(tf.constant([value]),p)])
                self.assertAlmostEqual(float(opt.learning_rate.numpy()),lr,places=7)
            p,q=tf.Variable([1.]),tf.Variable([1.]);opt=cls(window_size=1)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');opt.apply_gradients([(tf.constant([3.]),p),(None,q)])
            self.assertEqual(float(opt.last_grad_norm.numpy()),3.)
            np.testing.assert_array_equal(q.numpy(),[1.])

    def test_rejects_invalid_arguments_and_sparse_gradients(self):
        for cls,_,_ in VARIANTS:
            for window in [0,-1,True,1.5]:
                with self.assertRaises(ValueError):cls(window_size=window)
            for rate in [-1.,float('nan'),float('inf'),True,lambda:.1,tf.constant(.1)]:
                with self.assertRaises(ValueError):cls(learning_rate=rate)
            with self.assertRaises(ValueError):cls(gradient_accumulation_steps=2)
            opt=cls();p=tf.Variable([[1.,1.],[1.,1.]])
            sparse=tf.IndexedSlices(values=tf.constant([[1.,1.]]),indices=tf.constant([0]),dense_shape=(2,2))
            with self.assertRaises(ValueError):opt.apply_gradients([(sparse,p)])
            with self.assertRaises(ValueError):opt.apply_gradients([(None,p)])
            self.assertEqual(int(opt.step_count.numpy()),0)

    def test_nonfinite_norm_fails_before_parameter_updates(self):
        for compiled in [False,True]:
            for value in [float('nan'),float('inf')]:
                p=tf.Variable([1.]);opt=ZENITH_SGD(window_size=1)
                def step():opt.apply_gradients([(tf.constant([value]),p)])
                with self.assertRaises(tf.errors.InvalidArgumentError):(tf.function(step) if compiled else step)()
                np.testing.assert_array_equal(p.numpy(),[1.]);self.assertEqual(int(opt.step_count.numpy()),0)


if __name__=='__main__':unittest.main(verbosity=2)
