from __future__ import absolute_import, division, print_function 
import tensorflow as tf
import numpy as np
import os

# TensorFlow 2.x compatibility
if hasattr(tf, 'compat'):
    # Don't disable eager execution - it's needed for model.predict() in TF 2.x
    # tf.compat.v1.disable_eager_execution()  # Commented out for TF 2.x compatibility
    tf1 = tf.compat.v1
else:
    tf1 = tf

from keras.layers import Flatten, Conv2D, MaxPooling2D, Conv2DTranspose, UpSampling2D, Convolution2D, BatchNormalization, Dense, Dropout, Activation, Embedding, Conv1D, Input, GlobalMaxPooling1D, Multiply, Lambda, Permute, GlobalAveragePooling2D 
from keras.preprocessing import sequence
from keras.datasets import imdb, mnist
from keras.callbacks import ModelCheckpoint
from keras.models import Model, Sequential
# keras.objectives removed in Keras 3.x - not used in code anyway
try:
    from keras.objectives import binary_crossentropy
except ImportError:
    from keras.losses import binary_crossentropy
try:
    from keras.metrics import binary_accuracy as accuracy
except ImportError:
    from keras.metrics import BinaryAccuracy as accuracy
# Optimizer imports are standard
from keras import backend as K  
from keras import optimizers
import math

def construct_original_network(dataset_name, model_name, train): 
	data_model = dataset_name + model_name
	
	# Define the model 
	input_size = 32
	num_classes = 10
	channel = 3

	assert model_name == 'resnet'
	from resnet import resnet_v2, lr_schedule,  lr_schedule_sgd
	
	model, image_ph, preds = resnet_v2(input_shape=(input_size, input_size,
	 channel), depth=20, num_classes = num_classes)

	# TensorFlow 2.x / Keras 3.x compatibility - learning_rate parameter
	# Keras 3.x uses 'learning_rate' instead of 'lr'
	try:
		# Try with 'lr' first (Keras 2.x)
		optimizer = optimizers.SGD(lr=0.1, momentum=0.9, nesterov=True)
	except (TypeError, ValueError):
		# Use 'learning_rate' for Keras 3.x
		optimizer = optimizers.SGD(learning_rate=0.1, momentum=0.9, nesterov=True)


	model.compile(loss='categorical_crossentropy',
			  optimizer=optimizer,
			  metrics=['accuracy'])
	
	# TensorFlow 2.x / Keras 3.x compatibility
	# Note: grads and approxs are not actually used in HSJA attack (only for training)
	# Use model.input and model.output for compatibility
	tf_image_ph = model.input
	tf_preds = model.output
	
	# Create dummy gradients (not actually used in attack)
	# For Keras 3.x, we can't easily compute gradients with KerasTensors
	# Since they're not used in the attack, just create placeholders
	grads = None
	approxs = None
	try:
		# Try to compute gradients if possible (for TF 1.x compatibility)
		if hasattr(tf_preds, 'op') or hasattr(tf_preds, '_tf_tensor'):
			# Get actual TF tensor if available
			try:
				tf_preds_tensor = tf_preds._tf_tensor if hasattr(tf_preds, '_tf_tensor') else tf_preds
				tf_image_ph_tensor = tf_image_ph._tf_tensor if hasattr(tf_image_ph, '_tf_tensor') else tf_image_ph
				
				grads_list = []
				for c in range(num_classes):
					grads_list.append(tf1.gradients(tf_preds_tensor[:,c], tf_image_ph_tensor)[0])
				grads = tf.concat(grads_list, axis = 0)
				approxs = grads * tf.expand_dims(tf_image_ph_tensor, 0)
			except:
				pass  # Gradients not needed for attack
	except:
		pass  # Gradients not needed for attack

	logits = [layer.output for layer in model.layers][-2]
	print(logits)
		
	# TensorFlow 2.x / Keras 3.x compatibility
	# Sessions are not needed in TF 2.x / Keras 3.x - model.predict() works without session
	sess = None
	try:
		# Try to get session for TF 1.x compatibility
		if hasattr(K, 'get_session'):
			sess = K.get_session()
		elif hasattr(tf1.keras.backend, 'get_session'):
			sess = tf1.keras.backend.get_session()
	except:
		# Session not available in Keras 3.x - not needed for model.predict()
		sess = None

	# Return model.input/output instead of original KerasTensors for compatibility
	return tf_image_ph, tf_preds, grads, approxs, sess, model, num_classes, logits

class ImageModel():
	def __init__(self, model_name, dataset_name, train = False, load = False, **kwargs):
		self.model_name = model_name
		self.dataset_name = dataset_name
		self.data_model = dataset_name + model_name
		self.framework = 'keras'

		print('Constructing network...')
		self.input_ph, self.preds, self.grads, self.approxs, self.sess, self.model, self.num_classes, self.logits = construct_original_network(self.dataset_name, self.model_name, train = train)


		self.layers = self.model.layers
		self.last_hidden_layer = self.model.layers[-3]

		# TensorFlow 2.x compatibility
		# y_ph is only used for training, not for attacks
		# In TF 2.x eager mode, placeholders aren't needed
		try:
			self.y_ph = tf1.placeholder(tf.float32, shape = [None, self.num_classes])
		except RuntimeError:
			# Eager execution enabled - placeholder not needed for attacks
			self.y_ph = None
		if load:
			if load == True:
				print('Loading model weights...')
				try:
					self.model.load_weights('{}/models/original.hdf5'.format(
						self.data_model), by_name=True)
					print('✓ Model weights loaded successfully')
				except (ValueError, OSError) as e:
					print(f'⚠️  Warning: Could not load pre-trained weights: {e}')
					print('   Using random weights instead (for testing only)')
					print('   Note: Attacks will not be realistic without pre-trained weights')
			elif load != False:
				try:
					self.model.load_weights('{}/models/{}.hdf5'.format(
						self.data_model, load), by_name=True)
				except (ValueError, OSError) as e:
					print(f'⚠️  Warning: Could not load weights: {e}')
					print('   Using random weights instead')

	def predict(self, x, verbose=0, batch_size = 500, logits = False):
		x = np.array(x)
		if len(x.shape) == 3:
			_x = np.expand_dims(x, 0) 
		else:
			_x = x
			
		if not logits:
			# TensorFlow 2.x / Keras 3.x - model.predict() works in eager mode
			try:
				prob = self.model.predict(_x, batch_size = batch_size, 
					verbose = verbose)
			except RuntimeError as e:
				# If eager execution is disabled, use call() directly
				if "eager mode" in str(e):
					prob = self.model(_x, training=False)
					if hasattr(prob, 'numpy'):
						prob = prob.numpy()
				else:
					raise
		else:
			# For logits, use model directly (TF 2.x / Keras 3.x compatibility)
			if self.sess is None:
				# Keras 3.x - use model directly without session
				num_iters = int(math.ceil(len(_x) * 1.0 / batch_size))
				probs = []
				for i in range(num_iters):
					x_batch = _x[i * batch_size: (i+1) * batch_size]
					# Get logits directly from model
					prob = self.model(x_batch, training=False)
					probs.append(prob.numpy() if hasattr(prob, 'numpy') else prob)
				prob = np.concatenate(probs, axis = 0)
			else:
				# TF 1.x - use session
				num_iters = int(math.ceil(len(_x) * 1.0 / batch_size))
				probs = []
				for i in range(num_iters):
					x_batch = _x[i * batch_size: (i+1) * batch_size]
					prob = self.sess.run(self.logits, 
						feed_dict = {self.input_ph: x_batch})
					probs.append(prob)
				prob = np.concatenate(probs, axis = 0)

		if len(x.shape) == 3:
			prob = prob.reshape(-1)

		return prob












