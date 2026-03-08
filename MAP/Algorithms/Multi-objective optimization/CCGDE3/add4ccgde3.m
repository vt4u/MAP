%%% add in CCGDE3.m


%% Compute obj values
N2=35;
PopObj = Population.objs;
PopDec = Population.decs;
%% Non-dominated sorting
[FrontNo,~] = NDSort_V(PopObj,N2);

%% Calculate the crowding distance of each solution
CrowdDis = CrowdingDistance_V(PopObj,FrontNo);

%% Select the solutions in the last front based on their crowding distances
[~,Next]=sortrows([FrontNo;CrowdDis]',[1,-2]);
Next=Next(1:N2);

%% Population for next generation
PopDec = PopDec(Next,:);
PopObj = PopObj(Next,:);
PopDec =[PopDec;Problem.lower;Problem.upper];

%% Save to csv
[~,~]=mkdir([num2str(Problem.D),'temp']);
save([num2str(Problem.D),'temp/Ini_PopDec.mat'],'PopDec');
save([num2str(Problem.D),'temp/Ini_PopObj.mat'],'PopObj');

%% Use python model initialize population
global cuda
cmd=['CUDA_VISIBLE_DEVICES=',num2str(cuda),' /home/lyxx/anaconda3/envs/clip/bin/python python/GN.py',' ',num2str(Problem.M),' ',num2str(Problem.D),' ',num2str(Problem.N),' ',num2str(1)];
system(cmd);

%% Load the population
load([num2str(Problem.D),'temp/GN_PopDec.mat'])
rmdir([num2str(Problem.D),'temp'], 's')

Population = Problem.Evaluation(PopDec);

subDec1     = PopDec(:,Index==1);
subDec2     = PopDec(:,Index==2);
subDec1     = subDec1(1:80,:);
subDec2     = subDec2(1:80,:);

clear PopDec;