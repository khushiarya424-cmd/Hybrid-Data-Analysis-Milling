function [dataCell, dataTest]=generateAEBinputCantilever(pathToData, filename, splitTrain)
% AED, cantilever, data preprocessing
%
% Purpose : This function converts the matrix of data samples of the
% cantilever example to a cell where each sample is saved in a cell to use
% as input for the AED.
%
% Syntax :
%
% Input Parameters :
%
% Return Parameters :
%
% Description :
%
% Author : 
%    Anika Terbuch
%
% History :
% \change{1.0}{31-Mar-2022}{Original}
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%
%% Load the data
dataPath=fullfile(pathToData,filename);
load(dataPath);

samplesAll=size(Y,2);
idxUpperTrain=samplesAll*splitTrain;
yTrain=Y(:,1:idxUpperTrain);

% save each column in a cell of a cell array
dataCell={};
for i=1:size(yTrain,2)
    dataCell{i}=yTrain(:,i);
end

dataTest={};
for i=idxUpperTrain+1:size(Y,2)
    dataTest{i-idxUpperTrain}=Y(:,i);
end


