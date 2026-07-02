clear
close all

load('Data/Tool3DataOrdered.mat')

healthyIdx = [Tool3DataOrdered.Part] <= 2;
healthySignals = Tool3DataOrdered(healthyIdx);

dataCell = {};

for i = 1:length(healthySignals)
    dataCell{i} = healthySignals(i).y;
end

disp(length(dataCell))
disp(size(dataCell{1}))

% Convert healthy signals into a matrix

Yhealthy = [];

for i = 1:length(dataCell)
    Yhealthy(:,i) = dataCell{i};
end

size(Yhealthy)


% PCA basis functions

[coeff,score,latent] = pca(Yhealthy');

size(coeff)

latent(1:10)

figure
plot(coeff(:,1:6))
grid on
title('First 6 PCA Basis Functions')

Bc_milling = coeff(:,1:6);

size(Bc_milling)

save('Bc_milling.mat','Bc_milling')


figure

for p = 1:7

    idx = find([Tool3DataOrdered.Part] == p,1);

    subplot(4,2,p)

    plot(Tool3DataOrdered(idx).x,...
        Tool3DataOrdered(idx).y)

    title(['Part ',num2str(p)])

    grid on

end


meanSignal = mean(Yhealthy,2);

figure
plot(meanSignal)
grid on
title('Mean Healthy Signal')


figure

for p = 1:7

    idx = find([Tool3DataOrdered.Part] == p);

    signals = [];

    for k = idx
        signals(:,end+1) = Tool3DataOrdered(k).y;
    end

    meanPart = mean(signals,2);

    subplot(4,2,p)
    plot(meanPart)
    title(['Mean Part ',num2str(p)])
    grid on

end

