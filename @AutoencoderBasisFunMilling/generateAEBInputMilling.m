function [dataCell, dataTest]=generateAEBInputMilling(pathToData, filename, splitTrain)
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
dataPath = fullfile(pathToData,filename);
load(dataPath);    % loads Tool3DataOrdered

% Keep only healthy signals (Part 1 and Part 2)
healthyIdx = [Tool3DataOrdered.Part] <= 2;
healthySignals = Tool3DataOrdered(healthyIdx);

% Number of healthy signals
samplesAll = length(healthySignals);

% Train/Test split
idxUpperTrain = floor(samplesAll * splitTrain);

% Training set
dataCell = {};
for i = 1:idxUpperTrain
    dataCell{i} = healthySignals(i).y;
end

% Test set
dataTest = {};
for i = idxUpperTrain+1:samplesAll
    dataTest{i-idxUpperTrain} = healthySignals(i).y;
end


