function [encoderGradients] = gradientsRecErrOneNorm(encoderNet, x, basisFun, weighting)
% AED, AE, training
%
% Purpose : This function calculates the gradients of the reconstruction
% loss with respect to the learnables of the |encoderNet| and basis
% functions based on the one-norm % after the samples in |x| are passed through.
% The reconstruction loss is calculated as the One-Norm between |x| and |xRec|
% which  is the output of the decoder - the reconstruction. 
%
% Syntax :
%
% Input Parameters :
%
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
% compute the reconstruction loss between |x| and |xRec| according to the
% specified weighting of the errors

% inverse MAE error weighting
if(strcmp('MAE',weighting))
    oneNorm = AutoencoderBasisFun.inverseMeanAbsoluteErrorWeighting(x,constrainedOutput);
% inverse IQR error weighting
elseif(strcmp('IQR',weighting))
    oneNorm = AutoencoderBasisFun.inverseIQRErrorWeighting(x,constrainedOutput);

else

oneNorm=abs(x-constrainedOutput);
end

% calculate the reconstruction loss
recErr=sum(oneNorm,[1,2,3]);


%% Gradient computation
% compute the gradients of the loss with respect to the learnables of the
% encoder (encoderNet.Learnables) and of the decoder
% (decoderNet.Learnables)

% gradients of learnables of both networks by calling the dlgradient function
[encoderGradients]=dlgradient(recErr, ...
    encoderNet.Learnables);
