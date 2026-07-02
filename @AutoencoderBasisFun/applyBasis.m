function constrainedOutput=applyBasis(latentRepresentation, basisFunctions)
% <AEB>
%
% Purpose : This function applies the basis function decoding to the latent
% representation passed to the function. 
%
% Syntax :
%
% Input Parameters :
% -latentRepresentation: dl-array with dimensions CxBxT whereas the
% channels are used as the coefficients for the basis function
% multiplication.
% -basisFunctions: matrix [nrObservations, coefficients] containing the
% basis functions; each row a basis function. 
%
% Return Parameters :
% constrainedOutput: dlarray of the size 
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
%%
% convert the matrix of basis functions into a dl-array
dlBasis=dlarray(basisFunctions);
% bias-zero - no offset needed
bias = zeros(size(basisFunctions,1),1);
% multiplication Bc*alpha
constrainedOutput=fullyconnect(latentRepresentation,dlBasis,bias);