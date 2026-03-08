%% 1. 切换到第 4 张显卡
clear; 
gpuID = 3; % MATLAB 里的第 4 张卡对应 nvidia-smi 的 GPU 3
try
    gg = gpuDevice(gpuID); 
    fprintf('已选中显卡: [%d] %s\n', gpuID, gg.Name);
    % 注意：如果卡已经被其他程序占满，reset 只能清理 MATLAB 自己的部分
    reset(gg); 
catch ME
    error('无法访问 GPU %d，请确认显卡是否存在。', gpuID);
end

%% 2. 贪婪占用算法
global gpuMemoryFull; % 使用全局变量防止被清除
gpuMemoryFull = {}; 
count = 0;

% 定义步长：从 100MB 开始，逐步细化到 1MB
stepSizesMB = [100, 50, 20, 10, 5, 1]; 

fprintf('开始占用 GPU %d 剩余显存...\n', gpuID);

for s = 1:length(stepSizesMB)
    currentStep = stepSizesMB(s) * 1024 * 1024;
    fprintf('--- 正在尝试填充 %.0f MB 块 ---\n', stepSizesMB(s));
    
    while true
        % 检查实时剩余，留 0.5MB 给系统记账
        if gg.FreeMemory < (currentStep + 0.5*1024^2)
            break; 
        end
        
        try
            count = count + 1;
            % 分配 uint8 数组（1字节/元素）
            gpuMemoryFull{count} = parallel.gpu.GPUArray.zeros(1, currentStep, 'uint8');
        catch
            % 如果报错，说明当前步长的连续空间已耗尽，跳到更小步长
            break; 
        end
    end
end

%% 3. 统计结果
totalAllocated = 0;
for i = 1:length(gpuMemoryFull)
    totalAllocated = totalAllocated + numel(gpuMemoryFull{i});
end

fprintf('\n✅ 占用操作完成！\n');
fprintf('MATLAB 成功抢占: %.2f MB\n', totalAllocated / 1024^2);
fprintf('GPU 最终剩余: %.2f MB\n', gg.FreeMemory / 1024^2);