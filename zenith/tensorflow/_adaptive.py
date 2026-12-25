"""Tensor-backed ZENITH history, shared by native Keras optimizer subclasses."""

import math
import numbers

import tensorflow as tf


class _ZenithAdaptive:
    def __init__(self, *, learning_rate, window_size=5000, **kwargs):
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        if (isinstance(learning_rate, bool) or not isinstance(learning_rate, numbers.Real)
                or not math.isfinite(learning_rate) or learning_rate < 0):
            raise ValueError("ZENITH requires a finite nonnegative scalar learning_rate, not a schedule")
        if kwargs.get("gradient_accumulation_steps") is not None:
            raise ValueError("Accumulate gradients manually and call apply_gradients once per update")
        if tf.keras.backend.backend() != "tensorflow":
            raise ValueError("zenith.tensorflow requires the TensorFlow Keras backend")
        if tf.distribute.get_strategy().num_replicas_in_sync > 1:
            raise ValueError("ZENITH currently supports single-replica TensorFlow training")
        super().__init__(learning_rate=float(learning_rate), **kwargs)
        self.window_size = window_size
        self.lr_window = self.add_variable(shape=(window_size,), dtype="float64", name="zenith_window")
        self.lr_window_sum = self.add_variable(shape=(), dtype="float64", name="zenith_sum")
        self.lr_max_so_far = self.add_variable(shape=(), dtype="float64", name="zenith_max")
        self.step_count = self.add_variable(shape=(), dtype="int64", name="zenith_steps")
        self.last_grad_norm = self.add_variable(shape=(), dtype="float64", name="zenith_last_norm")
        self._zenith_initial_lr = self.add_variable(shape=(), dtype="float64", name="zenith_initial_lr")
        self._zenith_initial_lr.assign(tf.constant(float(learning_rate), tf.float64))
        # A resource denominator prevents graph constant-folding from replacing
        # division by a rounded reciprocal (which changes float64 history by ULPs).
        self._zenith_window_size = self.add_variable(shape=(), dtype="int64", name="zenith_window_size")
        self._zenith_window_size.assign(tf.constant(window_size, tf.int64))

    def apply(self, grads, trainable_variables=None):
        """Measure raw/unscaled gradients, take the native step, then set next LR."""
        grads = list(grads)
        if not grads:
            return super().apply(grads, trainable_variables)
        if tf.distribute.get_strategy().num_replicas_in_sync > 1:
            raise ValueError("ZENITH currently supports single-replica TensorFlow training")
        present = [g for g in grads if g is not None]
        if not present:
            raise ValueError("No gradients provided for any variable")
        if any(isinstance(g, tf.IndexedSlices) for g in present):
            raise ValueError("ZENITH requires dense gradients, not IndexedSlices")
        if trainable_variables is not None:
            trainable_variables = list(trainable_variables)
            if not self.built:
                self.build(trainable_variables)
        norm_dtype = tf.float64 if any(tf.convert_to_tensor(g).dtype == tf.float64 for g in present) else tf.float32
        norm_grads = [tf.cast(g, norm_dtype) for g in present]
        loss_scale = getattr(self, "loss_scale_factor", None)
        if loss_scale is not None:
            norm_grads = [g / tf.cast(loss_scale, norm_dtype) for g in norm_grads]
        norm = tf.debugging.check_numerics(tf.linalg.global_norm(norm_grads), "Nonfinite ZENITH gradient norm")
        # Reject invalid norms before any parameter update in eager AND graph mode.
        with tf.control_dependencies([norm]):
            result = super().apply(grads, trainable_variables)
        # Learning-rate reads in the native update precede this resource write.
        with tf.control_dependencies([tf.identity(self.iterations)]):
            self._advance_window(tf.cast(norm, tf.float64))
        return result

    def _advance_window(self, norm):
        index = tf.math.floormod(self.step_count, tf.cast(self.window_size, tf.int64))
        oldest = tf.gather(self.lr_window, index)
        # Preserve the reference's subtract-oldest, then add-newest arithmetic.
        running = tf.cond(self.step_count >= self.window_size,
                          lambda: self.lr_window_sum - oldest,
                          lambda: tf.identity(self.lr_window_sum))
        running = running + norm
        with tf.control_dependencies([running]):
            # A resource scatter writes one entry, not a copy of the entire window.
            write = self.lr_window.value.scatter_nd_update(tf.reshape(index, (1, 1)), tf.reshape(norm, (1,)))
        with tf.control_dependencies([write]):
            # Keras 3.3 wrapper assignments return None; the backing TensorFlow
            # resource operations provide dependency tensors on every version.
            summed = self.lr_window_sum.value.assign(running)
            recorded = self.last_grad_norm.value.assign(norm)
        with tf.control_dependencies([summed, recorded]):
            count = self.step_count.value.assign_add(1)

        def update_lr():
            mean = running / tf.cast(self._zenith_window_size, tf.float64)
            peak = self.lr_max_so_far.value.assign(tf.maximum(self.lr_max_so_far, mean))
            next_lr = tf.cond(peak > tf.constant(1e-8, tf.float64),
                              lambda: self._zenith_initial_lr * (mean / peak),
                              lambda: tf.identity(self._zenith_initial_lr))
            next_lr = tf.cast(next_lr, self.learning_rate.dtype)
            return tf.cond(tf.not_equal(next_lr, self.learning_rate),
                           lambda: self.learning_rate.value.assign(next_lr),
                           lambda: tf.identity(self.learning_rate))

        return tf.cond(count >= self.window_size, update_lr, lambda: tf.identity(self.learning_rate))

    def get_config(self):
        config = super().get_config()
        # Config-only reconstruction starts fresh at the INITIAL LR, not a decayed LR.
        config.update(learning_rate=float(tf.keras.backend.get_value(self._zenith_initial_lr)),
                      window_size=self.window_size)
        return config
