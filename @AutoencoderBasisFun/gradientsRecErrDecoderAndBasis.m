function [encoderGradients, decoderGradients] = gradientsRecErrDecoderAndBasis(encoderNet,decoderNet, x,basisFun)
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
% \change{1.0}{19-Jan-2022}{Original}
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
% get the reconstructed representation by passing the latent 
% representation z through the decoder network - size of number
% coefficients

%reconstructedOutput=forward(decoderNet,latentRepresentation);

%reconstructedOutputConstrained = AutoencoderDeepCantilever.applyBasisFun(reconstructedOutput, basisFun);
dlBasis=dlarray(basisFun);
% bias-zero - no offset needed
bias = zeros(size(basisFun,1),1);

constrainedOutput=fullyconnect(latentRepresentation,dlBasis,bias);




%% MSE reconstruction loss
% compute the reconstruction loss between |x| and |xRec| in a  mean
% square sense
squares=(x-constrainedOutput).^2;
% calculate the reconstruction loss
recErr=sum(squares,[1,2,3]);


%% Gradient computation
% compute the gradients of the loss with respect to the learnables of the
% encoder (encoderNet.Learnables) and of the decoder
% (decoderNet.Learnables)

% gradients of learnables of both networks by calling the dlgradient function
[encoderGradients, decoderGradients]=dlgradient(recErr, ...
    encoderNet.Learnables);