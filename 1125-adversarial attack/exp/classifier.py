from exp import DeepNeuralNetwork
# XGBoost temporarily disabled - requires OpenMP
# from exp import XGBoost
from exp.utility import upper_attrs


class ClsPicker:
    XGB = 'xgb'
    DNN = 'dnn'

    @staticmethod
    def list_cls():
        return upper_attrs(ClsPicker)

    @staticmethod
    def load(name):
        if name == ClsPicker.XGB:
            raise ImportError("XGBoost not available - requires OpenMP runtime")
        if name == ClsPicker.DNN:
            return DeepNeuralNetwork
