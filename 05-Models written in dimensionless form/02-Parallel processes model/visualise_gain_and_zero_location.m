%% script used to visualise process gain and zero location as a function of K1 and K2.
%% Name: Edward Bras
%% Date: 2024-09-27
clc;clear;close all;

param.tau_1 = 1;%100;
param.tau_2 = 5;%10;

param.K1 = -5;
param.K2 = 1;%6;

K1_low = -10;
K1_high = 10;

% as functions of K1K2 space
tau_z_K1K2_space = @(K1,K2) ( param.tau_1.*( K1*param.tau_2 + K2*param.tau_1 )./( K1*param.tau_2 + K2*param.tau_1 + K1*(param.tau_1 - param.tau_2) ) );
char_time_K1K2_space = @(K1,K2) param.tau_1 + param.tau_2 - tau_z_K1K2_space(K1,K2);

Kp_K1K2_space = @(K1,K2) ( K1.*param.tau_2 + K2*param.tau_1 + K1.*(param.tau_1 - param.tau_2) )/param.tau_1;
zero_loc_K1K2_space = @(K1,K2) -1./(tau_z_K1K2_space(K1,K2)./char_time_K1K2_space(K1,K2)); %-1./( param.tau_1.*( K1*param.tau_2 + K2*param.tau_1 )./( K1*param.tau_2 + K2*param.tau_1 + K1*(param.tau_1 - param.tau_2) ) );

K1_lvls = linspace(K1_low,K1_high,1000); %linspace(-200,200,1000);
K2_lvls = K1_lvls;

[KK11,KK22] = meshgrid(K1_lvls,K2_lvls);

% as functions of tau1tau2 space
tau_z_tau1tau2_space = @(tau_1,tau_2) -1./( tau_1.*( param.K1*tau_2 + param.K2*tau_1 )./( param.K1*tau_2 + param.K2*tau_1 + param.K1*(tau_1 - tau_2) ) );
char_time_tau1tau2_space = @(tau_1,tau_2) param.tau_1 + param.tau_2 - tau_z_tau1tau2_space(tau_1,tau_2);

Kp_tau1tau2_space = @(tau_1,tau_2) ( param.K1*tau_2 + param.K2*tau_1 + param.K1.*(tau_1 - tau_2) )./tau_1;
zero_loc_tau1tau2_space = @(tau_1,tau_2) -1./(tau_z_tau1tau2_space(tau_1,tau_2)./char_time_tau1tau2_space(tau_1,tau_2)); %-1./( tau_1.*( param.K1*tau_2 + param.K2*tau_1 )./( param.K1*tau_2 + param.K2*tau_1 + param.K1*(tau_1 - tau_2) ) );

tau1_lvls = linspace(0,1,1000);
tau2_lvls = tau1_lvls;

[tau11,tau22] = meshgrid(tau1_lvls,tau2_lvls);

%% plots
% % visualise as functions of K1K2 space
% subplot(2,1,1);
% surf(KK11,KK22,Kp_K1K2_space(KK11,KK22)); shading interp;
% set(gca,'FontSize',20); set(gcf,'Color','w');
% xlabel('K_1'); ylabel('K_2'); zlabel('K_p');
% 
% subplot(2,1,2);
% surf(KK11,KK22,zero_loc_K1K2_space(KK11,KK22)); shading interp;
% set(gca,'FontSize',20); set(gcf,'Color','w');
% xlabel('K_1'); ylabel('K_2'); zlabel('zero location');
% 
% figure
% 
% % visualise as functions of tau1tau2 space
% subplot(2,1,1);
% surf(tau11,tau22,Kp_tau1tau2_space(tau11,tau22)); shading interp;
% set(gca,'FontSize',20); set(gcf,'Color','w');
% xlabel('\tau_1'); ylabel('\tau_2'); zlabel('K_p');
% 
% subplot(2,1,2);
% surf(tau11,tau22,zero_loc_tau1tau2_space(tau11,tau22)); shading interp;
% set(gca,'FontSize',20); set(gcf,'Color','w');
% xlabel('\tau_1'); ylabel('\tau_2'); zlabel('zero location');
% zlim([-10,10]);

%%
figure
plot(K1_lvls,zero_loc_K1K2_space(K1_lvls,param.K2*ones(size(K1_lvls))),'LineWidth',2);
set(gca,'FontSize',20); set(gcf,'Color','w');
xlabel('K_1'); ylabel('zero location (dimensionless)');