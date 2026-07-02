function weightedError = inverseMeanAbsoluteErrorWeighting(data,prediction)
% <keywords>
%
% Purpose : This function calculates the one-norm error weighted with the
% inverse of the mean-absolute error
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
% \change{1.0}{13-Mar-2023}{Original}
%
% --------------------------------------------------
% (c) 2023, Anika Terbuch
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


    % convert the dlarray to a matrix 
    data=extractdata(data);
    % channel-wise mean absolute error

    absErrBatch=abs(errt);
    N=size(absErrBatch,1);
    absMAEBatch=sum(absErrBatch).*1/N;
    % the error at the ends -> fix points is zero -> cut out these portions
    % -> not invertible
    cutMAE=absMAEBatch(2:end-1);
    % invert the matrix containing the errors
    invMAE=1./cutMAE;

  %  sumInvMAE=1000*sum(invMAE);

 %   normInvMAE=invMAE./sumInvMAE;


    % convert vector to diagonal matrix with the MAE on the diagonal
    invMAEtrain=diag([1,invMAE,1]);

    % convert the matrix to a dl-array
    dlMAE=dlarray(invMAEtrain);
    bias2=zeros(size(err,1),1);

    % first multiplication
    f1=fullyconnect(err,dlMAE,bias2);

    %convert the output to a dl-array
    weightedError=dlarray(f1);