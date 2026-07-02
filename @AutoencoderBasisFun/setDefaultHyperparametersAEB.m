function setDefaultHyperparametersAEB(obj)
% default Hyperparameters, AED
%
% Purpose : This function sets the hyperparameters of objects of the class
% AutoencoderDeep to default values.
%
% Syntax : 
%
% Input Parameters :
% obj: AutoencoderDeep
%
% Return Parameters :
%
% Description :
%
% Author :
%    Anika Terbuch
%
% History :
% \change{1.0}{14-Jan-2022}{Original}
% \change{2.0}{09-Feb-2022}
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%
%%
% Struct which contains the default hyperparameters
defaultStruct=struct();

%% define the default values

% number of neurons in the layers of the encoder
defaultNeuronsEncoder=[50];
% dimension of the latent space
defaultLatentDim=2;
% number of epochs (runs through the training set) during training
defaultNumberEpoch=20;
% number of features passed to the network -> automatically adjusted when 
% the training data is passed to the network when calling the training 
% function trainAED()
defaultNumberFeature=1;
% initial learning rate used for the training with the adamupdate
% (adaptive momentum estimation - adaptive learning rate)
defaultLearningRate=0.01;
% size of a mini-batch during training - number of samples which is passed
% through the network before a gradient step is done
defaultMiniBatchSize=25;
% environment on which the learning is executed - auto - it is checked if
% hardware for gpu-learning is available if not the learning is executed on
% the cpu
defaultExecutionenvirionment='auto';
% which types of layers are used in the encoder
defaultLayersEncoder={'FC'};
% type of latent space
defaultAutoencoderType='AE';
% output transfer function - function which is applied on the outputs of
% the decoder
defaultOutputTransferFunction='none';

% hyperparameter for Inverse-variance weighting during training
defaultInverseVarianceWeighting='off';

% conditional hyperparameter - only added to the struct when the
% AutoencoderType=='VAE'
% lambda - weigthing of the Kullback-Leibler-term of the cost function of
% the variatonal autoencoder
defaultWeightingKL=1;



% create the fields of the struct and assign the pre-defined default
% values
defaultStruct.AutoencoderType=defaultAutoencoderType;
defaultStruct.LayersEncoder=defaultLayersEncoder;
defaultStruct.NeuronsEncoder=defaultNeuronsEncoder;
defaultStruct.LatentDim=defaultLatentDim;
defaultStruct.NumberEpoch=defaultNumberEpoch;
defaultStruct.NumberFeature=defaultNumberFeature;
defaultStruct.LearningRate=defaultLearningRate;
defaultStruct.MiniBatchSize=defaultMiniBatchSize;
defaultStruct.ExecutionEnvironment=defaultExecutionenvirionment;
defaultStruct.WeightingKL=defaultWeightingKL;
defaultStruct.InverseVarianceWeighting=defaultInverseVarianceWeighting;
defaultStruct.OutputTransferFunction=defaultOutputTransferFunction;

% assign the default hyperparameter struct to the object
obj.Hyperparameters=defaultStruct;











