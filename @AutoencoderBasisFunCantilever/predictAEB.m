function [reconstructedOutput, latentRepresentation, dataTest] = predictAEB(obj,pathToData, filename)
% <keywords>
%
% Purpose : This function performs an encoding followed by an decoding on
% the data in |pathToData| with a trained encoder and decoder.
%
% Syntax :
%
% Input Parameters :
% -obj: AutoencoderDeep
% -pathToData: path to the site-folder with the data which should be
% encoded and decoded
%
% Return Parameters :
% -reconstructedOutput: output of the decoder (cell - each sample encoded
% into a cell)
% -latentRepresentation: output of the encoder after performing the
% reparametrization trick (cell array)
% -originalInput: input samples to the AutoencoderDeep (cell array)
%
% Description :
%
% Author : 
%    Anika Terbuch
%
% History :
% \change{1.0}{21-Jan-2022}{Original}
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%

%% Initializations
reconstructedOutput={};
latentRepresentation={};
%% Data preprocessing
% convert data from mat-files into cells
[dataTrain,  dataTest] = AutoencoderBasisFunCantilever.generateAEBinputCantilever(pathToData, filename, obj.SplitTrain);
allData={dataTrain{:},dataTest{:}};
% save the original input preprocessed into a cell array
originalInput=allData';
% get the latent representation and the reconstruction of the test data

[latentRepresentation, reconstructedOutput]=obj.reconstructionAED(dataTest);
end
