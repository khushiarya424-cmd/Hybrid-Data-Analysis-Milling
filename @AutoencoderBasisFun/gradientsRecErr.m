function [encoderGradients] = gradientsRecErr(encoderNet, x, basisFun,inverseVarianceWeighting)
% AED, AE, training
%
% Purpose : This function calculates the gradients of the reconstruction
% loss with respect to the learnables of the |encoderNet| and |decoderNet|
% after the samples in |x| are passed through.
% The reconstruction loss is calculated as the MSE between |x| and |xRec|
% which  is the output of the decoder - the reconstruction. 
%
% Syntax :
%
% Input Parameters :
% - encoderNet: neural network that forms the encoder of the AEB
% - x: training data as dl-array
% - basisFun: basis functions which are used as non-trainable 
%  weights of the decoder
% - inverseVarianceWeighting: indicates if the channels should be weighted
% according to the inverse of the variance of a mini-batch ('on') or not
% ('off')
%
% Return Parameters :
%
% Description :
%
% Author : 
%    Anika Terbuch
%
% History :
% \change{1.0}{26-Apr-2022}{Original}
% \change{2.0}{12-Dec-2022} adding inverse variance weighted training
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%


%% Encodings
% get the encodings (latent representation/ latent code z) of the samples
% in |x| 
% pass the samples in |x| through the encoder
latentRepresentation=forward(encoderNet,x);

%% Decodings
% get the reconstructed representation by applying the basis functions to
% the latent representation which is representing the coefficients
constrainedOutput=AutoencoderBasisFun.applyBasis(latentRepresentation,basisFun);
%% MSE reconstruction loss
% compute the reconstruction loss between |x| and |xRec| in a  mean
% square sense


% if inverse variance weighted training is chosen
if(strcmp('on',inverseVarianceWeighting))
    
    squares = AutoencoderBasisFun.inverseVarianceWeighting(x,constrainedOutput);
else
  
    squares=(x-constrainedOutput).^2;

end

% calculate the reconstruction loss
recErr=sum(squares,[1,2,3]);


%% Gradient computation
% compute the gradients of the loss with respect to the learnables of the
% encoder (encoderNet.Learnables) 
% gradients of learnables of the encoder by calling the dlgradient function
[encoderGradients]=dlgradient(recErr, ...
    encoderNet.Learnables);
