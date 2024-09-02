%% Script used to visualise the effects of changing model gains K3 and K8 on the 
%% process gain and zero location in the parallel structure model.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clear;close all;

%% define parameters
param.K1 = -1;
param.tau_1 = 10;

param.K6 = 0;
param.tau_2 = 10;

param.K3_setting = 1;
param.K8_setting = -2;%0;

%% define gain and zero location as functions of gain K8
Kp = @(K3,K8) ( K3 + param.K1*K8 )/( 1 - param.K1*param.K6 );

zero_location = @(K3,K8) -1*( K3 + param.K1*K8 )./( K3*param.tau_2 );

% xi = @(tau_1) ( (tau_1 + param.tau_2)./(1 - param.K1*param.K6) )./( 2*sqrt(tau_1*param.tau_2./( 1 - param.K1*param.K6 )) );

%% define an input space of K8 values
kk33 = linspace(-10,10,100);
kk88 = linspace(-10,10,100);

[KK33,KK88] = meshgrid(kk33,kk88);

%% evaluate gain and zero location over the input space
subplot(1,2,1)
mesh(KK33,KK88,Kp(KK33,KK88)); hold on; %shading interp; 
set(gca,'FontSize',25);
set(gcf,'Color','w');

xlabel('K_3'); ylabel('K_8'); zlabel('K_p');

plot3(param.K3_setting,param.K8_setting,Kp(param.K3_setting,param.K8_setting),'r+','LineWidth',2,'MarkerSize',20)

% zlim([0,2]);

view([10,50]);

set(gca,'gridAlpha',0.8);

subplot(1,2,2)
mesh(KK33,KK88,zero_location(KK33,KK88)); hold on; %shading interp;
set(gca,'FontSize',25);
set(gcf,'Color','w');

xlabel('K_3'); ylabel('K_8'); zlabel('\tau_z');

plot3(param.K3_setting,param.K8_setting,zero_location(param.K3_setting,param.K8_setting),'r+','LineWidth',2,'MarkerSize',20)

zlim([-1,1]);

view([10,10]);

set(gca,'gridAlpha',0.8);

% yline(0,'k--','LineWidth',1);
% xline(param.K8_setting,'k--','LineWidth',1);