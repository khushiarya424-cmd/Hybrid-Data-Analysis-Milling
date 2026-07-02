function weightedError = inverseIQRErrorWeighting(data,prediction)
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
% - weighted error: error weighted by IQR (1-norm)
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

    N=size(errt,1);



    % convert the dlarray to a matrix 
    data=extractdata(data);
    % channel-wise IQR
    channelIQR=iqr(errt,1)*1/N;
    

    % the IQR at the ends -> fix points is zero -> cut out these portions
    % -> not invertible
    cutIQR=channelIQR(2:end-1);
    % convert vector to diagonal matrix with the IQR on the diagonal
    matIQRtrain=diag([1,cutIQR,1]);
    % invert the matrix containing the errors
    invIQRtrain=matIQRtrain^-1;
    % convert the matrix to a dl-array
    dlIQR=dlarray(invIQRtrain);
    bias2=zeros(size(err,1),1);

    % first multiplication
    f1=fullyconnect(err,dlIQR,bias2);

    %convert the output to a dl-array
    weightedError=dlarray(f1);