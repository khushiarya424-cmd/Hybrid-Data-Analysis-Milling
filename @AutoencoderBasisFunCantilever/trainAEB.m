function trainAEB(obj,pathToData, filename, splitTrain,basisFun)
% <keywords>
%
% Purpose : This function sets up the network of the AutoencoderBasisFcn -
% the encoder and the basis functions - 
% according to the hyperparameters specified in the struct of 
% hyperparameters and passed basis functions and trains them according to the
% hyperparameters.
%
% Syntax :
%
% Input Parameters :
% - obj: object of the class AutoencoderDeep
% - pathToData - path to folder of the mat file
% - filename: filename of the mat file with the cantilever data
% - splitTrain: split of data which is used for training
% - basisFun: set of basis functions
%
% Return Parameters :
%
% Description :
%
% Author :
%    Anika Terbuch
%
% History :
% \change{1.0}{17-Jan-2022}{Original}
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%
%

%% Set property splitTrain
obj.SplitTrain=splitTrain;
%% Data preprocessing
% extract the point-data for all mat-files which are in the site-folder of
% |pathToData|
% save the data corresponding to a point - one file - in a cell of a cell
% array
[dataCell, ~]=AutoencoderBasisFunCantilever.generateAEBinputCantilever(pathToData, filename, obj.SplitTrain);
obj.BasisFunctions=basisFun;

obj.setUpAndTrainAEB(dataCell,basisFun);

%% set the parameter of the autoencoder |dataTrain| 
obj.DataTrain=pathToData;

end





