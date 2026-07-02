function setUpAndTrainAEB(obj,data,basisFun)
% train, AEB, set up network
%
% Purpose : This function warps the functions for setting up the encoder
% and basis functions and training the network.
%
% Syntax :
%
% Input Parameters :
% obj: AutoencoderBasisFun
% data: data the AutoencoderBasisFun should be trained on, each sample should
% be stored in a cell of a cell array
%
% Return Parameters :
%
% Description :
% This function firstly adjustes the number of features according to the
% data the AutoencoderDeep should be trained on.
% After that it sets up the encoder network according to the
% hyperparameters specified.
% Finally, it trains the networks on the data according to the specified
% loss function by the type of autoencoder used.
% The decoding is performed by multiplying the coefficients learned -
% latent encoding with the basis functions to get the reconstructed,
% constrained  representation.
%
% Author : 
%    Anika Terbuch
%
% History :
% \change{1.0}{26-Apr-2022}{Original}
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%
%% Set the number of features
% set the number of features to the number of input channels of the
% dlarray|data|
obj.Hyperparameters.NumberFeature=size(data{1},1);

% set the latent dimension - number of coefficients in the basis functions
obj.Hyperparameters.LatentDim=size(basisFun,2);


%% Set up encoder and decoder

obj.setUpEncoderAEB()


%% Training of the encoder and decoder
% distinction between AE and VAE -> different loss function and

AutoencoderType=obj.Hyperparameters.AutoencoderType;


if strcmp(AutoencoderType, 'AE')
    obj.trainingLoopAEB(data,@AutoencoderBasisFun.gradientsRecErr, basisFun);
elseif strcmp(AutoencoderType,'VAE')
     obj.trainingLoopAEB(data,@AutoencoderBasisFun.gradientsRecErrAndKL,basisFun);
elseif strcmp(AutoencoderType,'ON')
     obj.trainingLoopAEB(data,@AutoencoderBasisFun.gradientsRecErrOneNorm,basisFun);

end



