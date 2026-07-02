function weightedError = inverseVarianceWeighting(data,prediction)
% <keywords>
%
% Purpose : This function calculates the error weighted by the inverse
% variance between the data and the prediction. 
%
% Syntax :
%
% Input Parameters :
% - data: data that is passed through the AEB
% - prediction: reconstructed output of the AEB
%
% Return Parameters :
% - weighted error: error weighted by the variance (2-norm!)
%
% Description :
%
% Author : 
%    Anika Terbuch
%
% History :
% \change{1.0}{13-Dec-2022}{Original}
%
% --------------------------------------------------
% (c) 2022, Anika Terbuch
% Chair of Automation, University of Leoben, Austria
% email: automation@unileoben.ac.at
% url: automation.unileoben.ac.at
% --------------------------------------------------
%
%% 

    % calculate the error matrix
    err=(data-prediction);
    % transpose the error matrix
    errt=extractdata(err)';


    % convert the dlarray to a matrix to calculate the variance
    data=extractdata(data);
    % channel-wise variance
    varBatch=var(data');
    % the variance at the ends - fixed points is zero -> cut out these
    % portions -> not invertible!
    cutVar=varBatch(2:end-1);
    % convert vector to diagonal matrix with the variance on the diagonal
    matVarTrain=diag([1,cutVar,1]);
    % invert the matrix containing the variances
    invVarTrain=(matVarTrain)^-1;
    % convert the variance matrix to a dl-array
    dlInv=dlarray(invVarTrain);
    bias2=zeros(size(err,1),1);
    
    % first multiplication
    f2=fullyconnect(err,dlInv,bias2);
    
    % second multiplication
    bias1=zeros(size(errt,1),1);
    f1=fullyconnect(f2,errt,bias1);
    %convert the output to a dl-array
    weightedError=dlarray(f1);