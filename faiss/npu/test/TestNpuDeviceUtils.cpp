/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * Licensed under the MIT License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/license/mit
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/NpuSocInfo.h>
#include <gtest/gtest.h>
#include <memory>
#include <utility>

using namespace faiss::npu;

// Global StandardNpuResources instance to ensure ACL stays initialized
// throughout all tests. It will be destroyed at program exit, calling
// aclFinalize only once at the end.
static std::unique_ptr<StandardNpuResources> g_testResources;

// Note: aclInit and aclFinalize are now handled automatically by
// StandardNpuResourcesImpl constructor/destructor.
// We use a global instance to ensure ACL is initialized once and
// finalized only at program exit.
class TestNpuDeviceUtils : public ::testing::Test {
   protected:
    void SetUp() override {
        // Ensure ACL is initialized via global StandardNpuResources instance
        if (getNumDevices() > 0) {
            if (!g_testResources) {
                g_testResources = std::make_unique<StandardNpuResources>();
            }
            // Set device 0 as default for all tests
            setCurrentDevice(0);
        }
    }

    void TearDown() override {
        // Don't destroy the global instance - keep ACL initialized for other
        // tests
    }
};

TEST_F(TestNpuDeviceUtils, GetNumDevices) {
    int numDevices = getNumDevices();
    EXPECT_GE(numDevices, 0);

    if (numDevices == 0) {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
    }
}

TEST_F(TestNpuDeviceUtils, GetCurrentDevice) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    // Ensure device 0 is set before getting current device
    setCurrentDevice(0);
    int device = getCurrentDevice();
    EXPECT_GE(device, 0);
    EXPECT_LT(device, getNumDevices());
}

TEST_F(TestNpuDeviceUtils, SetCurrentDevice) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    // Set device 0 first before getting current device
    setCurrentDevice(0);

    if (getNumDevices() == 1) {
        // Only one device, just test that we can get it
        int device = getCurrentDevice();
        EXPECT_EQ(device, 0);
        return;
    }

    // Test setting to different devices
    int originalDevice = getCurrentDevice();

    for (int i = 0; i < getNumDevices(); ++i) {
        setCurrentDevice(i);
        int currentDevice = getCurrentDevice();
        EXPECT_EQ(currentDevice, i);
    }

    // Restore original device
    setCurrentDevice(originalDevice);
}

TEST_F(TestNpuDeviceUtils, GetDeviceProperties) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    int device = 0;
    const auto& properties = getDeviceProperties(device);
    EXPECT_EQ(properties.deviceId, device);
    EXPECT_FALSE(properties.name.empty());
    EXPECT_GE(properties.totalMemory, properties.freeMemory);
    EXPECT_GT(properties.totalMemory, 0U);
    EXPECT_GT(properties.freeMemory, 0U);

    setCurrentDevice(device);
    const auto& current = getCurrentDeviceProperties();
    EXPECT_EQ(current.deviceId, device);
    EXPECT_EQ(current.name, properties.name);
}

TEST_F(TestNpuDeviceUtils, DeviceMemoryInfo) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    int device = 0;

    size_t freeMem = getFreeMemory(device);
    EXPECT_GT(freeMem, 0U);
    setCurrentDevice(device);
    EXPECT_GT(getFreeMemoryCurrentDevice(), 0U);
}

TEST_F(TestNpuDeviceUtils, DeviceScopeAndSynchronizeAllDevices) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    setCurrentDevice(0);
    {
        DeviceScope sameDevice(0);
        EXPECT_EQ(getCurrentDevice(), 0);
    }
    {
        // A negative id means no device switch and is useful for host-side
        // callers that only need scoped cleanup.
        DeviceScope noDevice(-1);
        EXPECT_EQ(getCurrentDevice(), 0);
    }
    if (getNumDevices() >= 2) {
        {
            DeviceScope switchDevice(1);
            EXPECT_EQ(getCurrentDevice(), 1);
        }
        EXPECT_EQ(getCurrentDevice(), 0);
    }
    EXPECT_NO_THROW(synchronizeAllDevices());
}

TEST_F(TestNpuDeviceUtils, AclEventSupportsMoveAndWait) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    setCurrentDevice(0);
    StandardNpuResources resources;
    auto provider = initializeTestResources(resources);
    aclrtStream stream = provider->getDefaultStream(0);

    AclEvent event(stream);
    event.streamWaitOnEvent(stream);
    event.cpuWaitOnEvent();

    AclEvent moved(std::move(event));
    moved.cpuWaitOnEvent();
    AclEvent assigned(stream);
    assigned = std::move(assigned);
    assigned.cpuWaitOnEvent();
    assigned = std::move(moved);
    assigned.cpuWaitOnEvent();
    assigned.streamWaitOnEvent(stream);
}

TEST_F(TestNpuDeviceUtils, MultipleDevices) {
    int numDevices = getNumDevices();

    if (numDevices < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    // Test switching between multiple devices
    for (int i = 0; i < numDevices; ++i) {
        setCurrentDevice(i);
        EXPECT_EQ(getCurrentDevice(), i);
    }
}

TEST_F(TestNpuDeviceUtils, SocInfoReportsConsistentRuntimeState) {
    // Cross-check the two independently cached SoC fields against each other:
    // hasDevice() must agree with the discovered device count.
    const auto& info = NpuSocInfo::getInstance();
    EXPECT_EQ(info.hasDevice(), info.getDeviceCount() > 0);
    if (info.hasDevice()) {
        const int current = getCurrentDevice();
        EXPECT_GT(info.getCoreNum(), 0);
        EXPECT_EQ(info.getCoreNum(), info.getCoreNum(current));
        EXPECT_GT(info.getCoreNum(/*device=*/0), 0);
    }
}

TEST_F(TestNpuDeviceUtils, ValidateNpuDeviceRejectsInvalidDeviceWithDetails) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int deviceCount = getNumDevices();

    // Out-of-range device: the message carries the context, the value and the
    // valid range [0, deviceCount - 1].
    try {
        validateNpuDevice(deviceCount, "UnitTest");
        FAIL() << "expected FaissException for device=" << deviceCount;
    } catch (const faiss::FaissException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("UnitTest: device="), std::string::npos)
                << message;
        EXPECT_NE(
                message.find("[0, " + std::to_string(deviceCount - 1) + "]"),
                std::string::npos)
                << message;
    }

    // Negative device: rejected with the nonnegative hint.
    try {
        validateNpuDevice(-1, "UnitTest");
        FAIL() << "expected FaissException for device=-1";
    } catch (const faiss::FaissException& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("UnitTest: device=-1"), std::string::npos)
                << message;
        EXPECT_NE(message.find("nonnegative"), std::string::npos) << message;
    }

    // Valid devices in [0, deviceCount) pass without throwing.
    for (int device = 0; device < deviceCount; ++device) {
        EXPECT_NO_THROW(validateNpuDevice(device, "UnitTest"));
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);

    // Set a fixed test seed for reproducibility
    faiss::npu::setTestSeed(100);

    return RUN_ALL_TESTS();
}
